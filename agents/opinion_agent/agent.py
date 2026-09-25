"""天途投研 Agent - 舆论 Agent（淘股吧 + 东方财富爬虫 + DeepSeek 情感分析）"""
import requests
import re
from datetime import datetime
from agents.base_agent import BaseAgent
from core.types import AgentRole
from llm.deepseek_client import DeepSeekClient


# ── User-Agent 池，防反爬 ──
UAS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/119.0 Safari/537.36",
]


def _ua():
    import random
    return random.choice(UAS)


class OpinionAgent(BaseAgent):
    name = "舆论 Agent"
    role = AgentRole.OPINION

    def _execute(self, ctx: dict) -> dict:
        hot_topics = []

        # 1. 东方财富股吧热搜（公开 API，无需登录）
        self.log("抓取东方财富股吧热搜...", "step")
        east_topics = self._fetch_eastmoney_hot()
        hot_topics.extend(east_topics)
        self.log(f"东方财富: {len(east_topics)} 条", "info")

        # 2. 淘股吧（HTML 解析，可能被反爬）
        self.log("抓取淘股吧热门帖...", "step")
        tg_topics = self._fetch_taoguba()
        hot_topics.extend(tg_topics)
        self.log(f"淘股吧: {len(tg_topics)} 条", "info")

        # 3. DeepSeek 情感分析（替换原来的简单猜测）
        self.log("DeepSeek 帖子情感分析...", "step")
        hot_topics = self._deepseek_sentiment(hot_topics)
        deepseek_ok = sum(1 for t in hot_topics if t.get("llm_done"))
        self.log(f"LLM 情感分析完成: {deepseek_ok}/{len(hot_topics)} 条", "info")

        # 4. 生成热度排行
        ranking = self._build_ranking(hot_topics)
        self.log(f"热度排行 TOP5: {[r['stock'] for r in ranking[:5]]}", "info")

        # 5. 生成预警
        alerts = self._check_alerts(ranking)

        ctx["hot_topics"] = hot_topics
        ctx["heat_ranking"] = ranking
        ctx["opinion_alerts"] = alerts
        ctx["opinion_done"] = True
        return ctx

    def _fetch_eastmoney_hot(self) -> list:
        """东方财富股吧热搜（公开 API）"""
        topics = []
        try:
            # 东方财富股吧热搜榜 API
            url = "https://emappdata.eastmoney.com/stockrank/getAllCurrentList"
            payload = {
                "appId": "appId01",
                "globalId": "786e4c21-70dc-435a-93bb-38",
                "marketType": "",
                "pageNo": 1,
                "pageSize": 20,
            }
            headers = {"User-Agent": _ua(), "Content-Type": "application/json"}
            resp = requests.post(url, json=payload, headers=headers, timeout=10)
            data = resp.json()
            if "data" in data:
                for item in data["data"][:10]:
                    sc = item.get("sc", "")
                    name = item.get("name", sc)
                    rank = item.get("rk", 999)
                    heat = max(100 - (rank - 1) * 5, 10)
                    topics.append({
                        "stock": name,
                        "code": sc,
                        "heat": heat,
                        "source": "东方财富",
                        "sentiment": self._guess_sentiment(heat),
                        "crawl_time": datetime.now().isoformat(),
                    })
        except Exception as e:
            self.log(f"东方财富 API 失败: {e}，使用模拟数据", "warn")
            topics = self._mock_eastmoney_topics()
        return topics

    def _fetch_taoguba(self) -> list:
        """淘股吧热门帖（HTML 解析）"""
        topics = []
        try:
            url = "https://www.taoguba.com.cn/hot"
            resp = requests.get(url, headers={"User-Agent": _ua()}, timeout=10)
            resp.encoding = "utf-8"
            # 提取帖子标题（包含中文的链接文本，长度3-15字）
            pattern = r'<a[^>]*href="[^"]*"[^>]*>([一-龥]{3,15})</a>'
            matches = re.findall(pattern, resp.text)
            # 只保留看起来像股票/板块的内容（2-6个汉字的简称）
            stock_pattern = re.compile(r'^[一-龥]{2,6}$')
            # 排除通用词汇（不是股票名的常见中文短语）
            generic_words = ["极速", "快讯", "论坛", "策略", "投资", "关注", "自选", "首页", "行情",
                             "数据", "资讯", "社区", "服务", "会员", "潜伏", "达人", "比赛", "实盘",
                             "热帖", "精华", "推荐", "排行", "搜索", "更多", "设置", "帮助", "关于"]
            for m in matches:
                m = m.strip()
                if not stock_pattern.match(m):
                    continue
                if any(w in m for w in generic_words):
                    continue
                topics.append({
                    "stock": m,
                    "code": "",
                    "heat": max(80 - len(topics) * 5, 20),
                    "source": "淘股吧",
                    "sentiment": "看多",
                    "crawl_time": datetime.now().isoformat(),
                })
                if len(topics) >= 10:
                    break
            # 如果没抓到有效内容，使用模拟数据
            if len(topics) < 3:
                self.log("淘股吧抓取内容不足，使用模拟数据", "warn")
                topics = self._mock_taoguba_topics()
        except Exception as e:
            self.log(f"淘股吧抓取失败: {e}，使用模拟数据", "warn")
            topics = self._mock_taoguba_topics()
        return topics

    def _deepseek_sentiment(self, topics: list) -> list:
        """用 DeepSeek 分析帖子情感，替代简单热度猜测"""
        client = DeepSeekClient()
        # 检查是否有 API key
        import os
        if not os.environ.get("DEEPSEEK_API_KEY"):
            self.log("未配置 DEEPSEEK_API_KEY，使用热度猜测", "warn")
            for t in topics:
                t["llm_sentiment"] = self._guess_sentiment(t.get("heat", 50))
                t["llm_confidence"] = 50
                t["llm_done"] = False
            return topics

        for t in topics:
            try:
                title = t.get("stock", "")
                source = t.get("source", "")
                heat = t.get("heat", 50)
                result = client.analyze_sentiment(title, source, heat)
                t["llm_sentiment"] = result.get("sentiment", "中性")
                t["llm_confidence"] = result.get("confidence", 50)
                t["llm_target"] = result.get("target_stock", "")
                t["llm_reason"] = result.get("reason", "")
                t["llm_done"] = True
                # 同步更新 sentiment 字段，方便下游消费
                t["sentiment"] = t["llm_sentiment"]
            except Exception as e:
                self.log(f"LLM 分析失败 [{t.get('stock','')}]: {e}", "warn")
                t["llm_sentiment"] = self._guess_sentiment(t.get("heat", 50))
                t["llm_confidence"] = 50
                t["llm_done"] = False
        return topics

    def _mock_eastmoney_topics(self) -> list:
        """东方财富模拟数据"""
        stocks = [
            ("贵州茅台", "600519.SH", 98), ("宁德时代", "300750.SZ", 92),
            ("比亚迪", "002594.SZ", 88), ("赛力斯", "601127.SH", 85),
            ("东方财富", "300059.SZ", 79), ("中国平安", "601318.SH", 72),
        ]
        return [
            {"stock": s, "code": c, "heat": h, "source": "东方财富", "sentiment": self._guess_sentiment(h),
             "crawl_time": datetime.now().isoformat()}
            for s, c, h in stocks
        ]

    def _mock_taoguba_topics(self) -> list:
        """淘股吧模拟数据"""
        topics = [
            {"stock": "贵州茅台", "heat": 95, "source": "淘股吧", "sentiment": "看多"},
            {"stock": "宁德时代", "heat": 88, "source": "淘股吧", "sentiment": "看空"},
            {"stock": "比亚迪", "heat": 80, "source": "淘股吧", "sentiment": "看多"},
            {"stock": "赛力斯", "heat": 82, "source": "淘股吧", "sentiment": "看多"},
        ]
        for t in topics:
            t["code"] = ""
            t["crawl_time"] = datetime.now().isoformat()
        return topics

    def _guess_sentiment(self, heat: int) -> str:
        """根据热度简单推测情绪"""
        if heat > 85:
            return "看多"  # 高热度通常是热门追捧
        elif heat < 30:
            return "看空"
        return "中性"

    def _build_ranking(self, topics: list) -> list:
        """聚合热度排行（同名股票合并），优先使用 LLM 情感分析结果"""
        merged = {}
        for t in topics:
            key = t["stock"]
            if key not in merged:
                merged[key] = {
                    "stock": t["stock"], "code": t["code"],
                    "heat": 0, "mentions": 0,
                    "sentiments": [], "llm_confidence_sum": 0, "llm_count": 0,
                }
            merged[key]["heat"] += t.get("heat", 0)
            merged[key]["mentions"] += 1
            merged[key]["sentiments"].append(t.get("sentiment", "中性"))
            if t.get("code") and not merged[key]["code"]:
                merged[key]["code"] = t["code"]
            # 统计 LLM 分析结果
            if t.get("llm_done"):
                merged[key]["llm_confidence_sum"] += t.get("llm_confidence", 50)
                merged[key]["llm_count"] += 1

        for m in merged.values():
            sents = m["sentiments"]
            # 如果某条帖子有 LLM 结果则优先用 LLM，否则用聚合计数
            if m["llm_count"] > 0:
                bullish = sents.count("看多")
                bearish = sents.count("看空")
                total = len(sents) or 1
                m["llm_used"] = True
                m["avg_confidence"] = round(m["llm_confidence_sum"] / m["llm_count"], 1)
                m["sentiment"] = "看多" if bullish > bearish else ("看空" if bearish > bullish else "中性")
                m["sentiment_ratio"] = round(bullish / total, 2)
            else:
                m["llm_used"] = False
                bullish = sents.count("看多")
                total = len(sents) or 1
                m["sentiment_ratio"] = round(bullish / total, 2)
                m["sentiment"] = "看多" if bullish > total / 2 else ("看空" if bullish == 0 else "中性")
            del m["sentiments"]

        ranking = sorted(merged.values(), key=lambda x: x["heat"], reverse=True)
        for i, r in enumerate(ranking):
            r["rank"] = i + 1
        return ranking

    def _check_alerts(self, ranking: list) -> list:
        """舆论异常预警"""
        alerts = []
        for r in ranking:
            # 突发热度（TOP1 且超过 80）
            if r["rank"] == 1 and r["heat"] > 80:
                alerts.append(f"{r['stock']} 突发高热（热度{r['heat']}，全市场第1）")
            # 集中看空（看多率 < 20%）
            if r.get("sentiment_ratio", 0.5) < 0.2 and r["mentions"] >= 2:
                alerts.append(f"{r['stock']} 舆论集中看空预警（看多率{int(r['sentiment_ratio']*100)}%）")
        return alerts
