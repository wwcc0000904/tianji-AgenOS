"""天途投研 Agent - 数据 Agent"""
from datetime import datetime, timedelta
from agents.base_agent import BaseAgent
from core.types import AgentRole


class DataAgent(BaseAgent):
    name = "数据 Agent"
    role = AgentRole.DATA

    def _execute(self, ctx: dict) -> dict:
        self.log("初始化 tushare 接口...", "step")
        import tushare as ts
        import os

        token = os.environ.get("TUSHARE_TOKEN", "")
        if not token:
            self.log("未配置 TUSHARE_TOKEN，使用模拟数据", "warn")
            return self._mock_execute(ctx)

        ts.set_token(token)
        pro = ts.pro_api()
        trade_date = self._last_trade_date(pro)
        self.log(f"交易日期: {trade_date}", "step")

        # 抓取全市场日线（尝试最近5个交易日）
        self.log("抓取全市场日线数据...", "step")
        df = None
        actual_date = trade_date
        for i in range(5):
            try_date = (datetime.now() - timedelta(days=i)).strftime("%Y%m%d")
            df = pro.daily(trade_date=try_date)
            if df is not None and len(df) > 0:
                actual_date = try_date
                break
            self.log(f"日期 {try_date} 无数据，尝试前一天...", "info")

        if df is not None and len(df) > 0:
            self.log(f"获取 {len(df)} 只股票日线（{actual_date}）", "info")
            ctx["daily_data"] = df
            ctx["trade_date"] = actual_date
            ctx["stock_count"] = len(df)

            # 获取股票名称+行业映射（带缓存）
            stock_names = self._load_stock_names_cache()
            stock_industry = self._load_stock_industry_cache()
            if not stock_names or not stock_industry:
                self._fetch_stock_industry(df, pro, ctx)
                stock_names = ctx.get("stock_names", {})
                stock_industry = ctx.get("stock_industry", {})
            else:
                self.log(f"从缓存加载股票名称: {len(stock_names)} 只, 行业: {len(stock_industry)} 只", "info")
            ctx["stock_names"] = stock_names
            ctx["stock_industry"] = stock_industry

            # 写入数据库
            self._save_daily(df)
        else:
            self.log("近5日均无数据，使用模拟数据", "warn")
            return self._mock_execute(ctx)

        # 拉取热门股票历史 K 线（用于技术指标计算）
        self._fetch_historical(ctx, pro)

        # 抓取龙虎榜
        self.log("抓取龙虎榜数据...", "step")
        try:
            dt_df = pro.top_list(trade_date=trade_date)
            if dt_df is not None and len(dt_df) > 0:
                self.log(f"龙虎榜: {len(dt_df)} 条", "info")
                ctx["dragon_tiger"] = dt_df
        except Exception as e:
            self.log(f"龙虎榜获取失败: {e}", "warn")

        # 抓取公告
        self.log("抓取最新公告...", "step")
        try:
            ann_df = pro.anns(trade_date=trade_date, fields="ts_code,title,ann_date")
            if ann_df is not None and len(ann_df) > 0:
                self.log(f"公告: {len(ann_df)} 条", "info")
                ctx["announcements"] = ann_df.head(20)
        except Exception as e:
            self.log(f"公告获取失败: {e}", "warn")

        return ctx

    def _fetch_historical(self, ctx: dict, pro, days=120):
        """拉取热门股票历史 K 线（用于技术指标计算）"""
        import time
        daily = ctx.get("daily_data")
        if daily is None or len(daily) == 0:
            return

        # 选股逻辑：高波动前30 + 高成交量前30，去重（tushare限频50次/分钟）
        by_change = daily.assign(abs_chg=daily["pct_chg"].abs()).nlargest(30, "abs_chg")
        by_volume = daily.nlargest(30, "vol")
        codes = list(dict.fromkeys(by_change["ts_code"].tolist() + by_volume["ts_code"].tolist()))

        end_date = ctx.get("trade_date", datetime.now().strftime("%Y%m%d"))
        start_date = (datetime.strptime(end_date, "%Y%m%d") - timedelta(days=days * 2)).strftime("%Y%m%d")

        self.log(f"拉取 {len(codes)} 只股票历史 K 线 ({start_date}~{end_date})...", "step")
        historical = {}

        for i, code in enumerate(codes):
            try:
                h = pro.daily(ts_code=code, start_date=start_date, end_date=end_date)
                if h is not None and len(h) >= 20:
                    historical[code] = h.sort_values("trade_date").reset_index(drop=True)
                if i < 3:  # 前3只打印调试
                    self.log(f"  {code}: {len(h) if h is not None else 0} rows", "info")
                time.sleep(1.2)  # tushare限频50次/分钟
            except Exception as e:
                self.log(f"  {code} 失败: {e}", "warn")

        if historical:
            ctx["historical_data"] = historical
            self.log(f"历史数据: {len(historical)} 只股票", "info")
        else:
            self.log("历史数据拉取为空", "warn")

    def _mock_execute(self, ctx: dict) -> dict:
        """无 token 时使用模拟数据"""
        import pandas as pd
        import numpy as np

        np.random.seed(42)
        codes = ["600519.SH", "000001.SZ", "300750.SZ", "002594.SZ", "601127.SH",
                 "600036.SH", "000858.SZ", "300059.SZ", "601318.SH", "002475.SZ"]
        names = ["贵州茅台", "平安银行", "宁德时代", "比亚迪", "赛力斯",
                 "招商银行", "五粮液", "东方财富", "中国平安", "立讯精密"]
        industries = ["白酒", "银行", "电池", "汽车整车", "汽车整车",
                      "银行", "白酒", "证券", "保险", "消费电子"]

        today = datetime.now().strftime("%Y%m%d")
        rows = []
        for i, (code, name) in enumerate(zip(codes, names)):
            base = np.random.uniform(10, 200)
            pct = np.random.uniform(-5, 8)
            rows.append({
                "ts_code": code, "trade_date": today,
                "open": round(base * 0.98, 2),
                "close": round(base, 2),
                "high": round(base * 1.03, 2),
                "low": round(base * 0.96, 2),
                "pct_chg": round(pct, 2),
                "vol": round(np.random.uniform(1e4, 1e6), 0),
                "amount": round(np.random.uniform(1e6, 1e8), 0),
            })

        df = pd.DataFrame(rows)
        self.log(f"模拟数据: {len(df)} 只股票", "info")

        ctx["daily_data"] = df
        ctx["trade_date"] = today
        ctx["stock_count"] = len(df)
        ctx["stock_names"] = dict(zip(codes, names))
        ctx["stock_industry"] = dict(zip(codes, industries))
        ctx["mock"] = True

        # 生成历史 K 线（60 天，用于技术指标计算）
        historical = {}
        for code in codes:
            h_rows = []
            price = np.random.uniform(20, 200)
            d = datetime.now()
            count = 0
            while count < 60:
                d -= timedelta(days=1)
                if d.weekday() >= 5:
                    continue
                ret = np.random.normal(0.0005, 0.025)
                price *= (1 + ret)
                price = max(price, 1)
                h_rows.append({
                    "ts_code": code, "trade_date": d.strftime("%Y%m%d"),
                    "open": round(price * 0.99, 2), "close": round(price, 2),
                    "high": round(price * 1.02, 2), "low": round(price * 0.97, 2),
                    "pct_chg": round(ret * 100, 2),
                    "vol": round(np.random.uniform(1e4, 1e6)),
                    "amount": round(np.random.uniform(1e6, 1e8)),
                })
                count += 1
            h_df = pd.DataFrame(h_rows)
            historical[code] = h_df.sort_values("trade_date").reset_index(drop=True)
        ctx["historical_data"] = historical

        return ctx

    def _last_trade_date(self, pro):
        """获取最近交易日"""
        from datetime import datetime, timedelta
        dt = datetime.now()
        for i in range(5):
            d = (dt - timedelta(days=i)).strftime("%Y%m%d")
            try:
                df = pro.trade_cal(exchange="SSE", start_date=d, end_date=d)
                if df is not None and len(df) > 0 and df.iloc[0]["is_open"] == 1:
                    return d
            except:
                pass
        return dt.strftime("%Y%m%d")

    def _save_daily(self, df):
        """存入数据库"""
        try:
            from storage.db import get_db
            db = get_db()
            rows = []
            for _, r in df.iterrows():
                rows.append((
                    r.get("ts_code"), r.get("trade_date"),
                    r.get("open"), r.get("close"), r.get("high"), r.get("low"),
                    r.get("pre_close"), r.get("change"), r.get("pct_chg"),
                    r.get("vol"), r.get("amount"),
                ))
            db.executemany(
                """INSERT OR REPLACE INTO daily_kline
                (ts_code, trade_date, open, close, high, low, pre_close, change, pct_chg, vol, amount)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""", rows
            )
            db.commit()
            self.log(f"已入库 {len(rows)} 条日线", "info")
        except Exception as e:
            self.log(f"入库失败: {e}", "warn")

    def _get_cache_path(self):
        """获取缓存文件路径"""
        import os
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "cache")
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, "stock_names.json")

    def _load_stock_names_cache(self) -> dict:
        """从缓存加载股票名称映射"""
        import json, os
        path = self._get_cache_path()
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # 缓存有效期 7 天
            import time
            if time.time() - data.get("ts", 0) > 7 * 86400:
                return {}
            return data.get("names", {})
        except Exception:
            return {}

    def _save_stock_names_cache(self, names: dict, industry: dict = None):
        """保存股票名称映射到缓存"""
        import json, time
        path = self._get_cache_path()
        try:
            data = {"ts": time.time(), "names": names}
            if industry:
                data["industry"] = industry
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False)
        except Exception as e:
            self.log(f"缓存保存失败: {e}", "warn")

    def _load_stock_industry_cache(self) -> dict:
        """从缓存加载股票行业映射"""
        import json, os
        path = self._get_cache_path()
        if not os.path.exists(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data.get("industry", {})
        except Exception:
            return {}

    def _fetch_stock_industry(self, df, pro, ctx: dict):
        """获取股票名称+行业映射，含多层兜底"""
        stock_names = {}
        stock_industry = {}

        # 方案1: stock_basic（可能不含 industry 列）
        try:
            self.log("获取股票名称+行业映射...", "step")
            basic = pro.stock_basic(fields="ts_code,name,industry")
            if basic is not None and len(basic) > 0:
                stock_names = dict(zip(basic["ts_code"], basic["name"]))
                if "industry" in basic.columns:
                    stock_industry = dict(zip(basic["ts_code"], basic["industry"].fillna("")))
                self.log(f"stock_basic: {len(basic)} 只, 行业: {len(stock_industry)} 只", "info")
        except Exception as e:
            self.log(f"stock_basic 失败: {e}", "warn")

        # 方案2: 从内置映射加载（兜底）
        if not stock_industry:
            self.log("从内置行业映射加载兜底...", "step")
            stock_industry = self._load_builtin_industry(stock_names or {row["ts_code"]: row["ts_code"] for _, row in df.iterrows()})
            self.log(f"内置映射: {len(stock_industry)} 只", "info")

        if not stock_names:
            stock_names = {row["ts_code"]: row["ts_code"] for _, row in df.iterrows()}

        # 保存到缓存
        self._save_stock_names_cache(stock_names, stock_industry)
        ctx["stock_names"] = stock_names
        ctx["stock_industry"] = stock_industry

    def _load_builtin_industry(self, stock_names: dict) -> dict:
        """从内置的行业关键词映射 + 硬编码映射推断行业"""
        # 硬编码市值前十常见股票 → 行业
        BUILTIN_MAP = {
            "600519.SH": "白酒", "000858.SZ": "白酒", "000568.SZ": "白酒",
            "600809.SH": "白酒", "002304.SZ": "白酒", "000596.SZ": "白酒",
            "600036.SH": "银行", "601166.SH": "银行", "600016.SH": "银行",
            "601398.SH": "银行", "601939.SH": "银行", "601288.SH": "银行",
            "601988.SH": "银行", "600000.SH": "银行", "600015.SH": "银行",
            "601328.SH": "银行", "601818.SH": "银行", "601009.SH": "银行",
            "000001.SZ": "银行", "002142.SZ": "银行",
            "601318.SH": "保险", "601628.SH": "保险", "601601.SH": "保险",
            "601336.SH": "保险", "601319.SH": "保险",
            "600030.SH": "证券", "601211.SH": "证券", "600837.SH": "证券",
            "601688.SH": "证券", "601066.SH": "证券", "002736.SZ": "证券",
            "300059.SZ": "证券",
            "300750.SZ": "新能源", "002594.SZ": "汽车整车", "601127.SH": "汽车整车",
            "000625.SZ": "汽车整车", "600104.SH": "汽车整车",
            "002475.SZ": "消费电子", "600745.SH": "消费电子", "002241.SZ": "消费电子",
            "601899.SH": "有色金属", "600585.SH": "建筑材料",
            "600276.SH": "医药生物", "300760.SZ": "医药生物", "000538.SZ": "医药生物",
            "600031.SH": "机械设备", "000651.SZ": "家用电器",
            "000333.SZ": "家用电器", "002415.SZ": "科技",
            "600887.SH": "食品饮料", "603288.SH": "食品饮料", "600882.SH": "食品饮料",
            "601857.SH": "能源", "600028.SH": "能源", "600900.SH": "电力",
            "601985.SH": "电力", "600886.SH": "电力", "600011.SH": "电力",
            "601668.SH": "建筑", "600703.SH": "半导体",
            "002230.SZ": "科技", "300124.SZ": "机械设备",
            "600309.SH": "化工", "002709.SZ": "新能源",
            "688981.SH": "半导体", "688012.SH": "半导体",
            "601390.SH": "建筑", "601186.SH": "建筑", "601800.SH": "建筑",
            "600048.SH": "房地产", "001979.SZ": "房地产", "600383.SH": "房地产",
            "002714.SZ": "农林牧渔", "000002.SZ": "房地产",
            "300274.SZ": "新能源", "601012.SH": "新能源",
            "002459.SZ": "新能源", "688599.SH": "新能源",
            "600438.SH": "新能源", "601615.SH": "新能源",
            "600690.SH": "家用电器", "000100.SZ": "消费电子",
            "002352.SZ": "交通运输", "601111.SH": "交通运输",
            "601919.SH": "交通运输", "002129.SZ": "电子",
            "600660.SH": "汽车零部件", "600741.SH": "汽车零部件",
            "601225.SH": "煤炭", "600188.SH": "煤炭",
            "601088.SH": "煤炭", "600546.SH": "煤炭",
            "600019.SH": "钢铁", "000983.SZ": "煤炭",
            "601006.SH": "交通运输", "001965.SZ": "交通运输",
            "002027.SZ": "传媒", "300413.SZ": "新能源",
            "603259.SH": "医药生物", "300015.SZ": "医药生物",
            "000661.SZ": "医药生物", "002821.SZ": "医药生物",
            "688256.SH": "科技", "688111.SH": "科技",
            "002371.SZ": "半导体", "688008.SH": "半导体",
        }

        result = {}
        for code in stock_names:
            if code in BUILTIN_MAP:
                result[code] = BUILTIN_MAP[code]

        # 未在硬编码映射中的，用关键词匹配
        keyword_rules = [
            ("银行", "银行"), ("证券", "证券"), ("保险", "保险"),
            ("白酒", "白酒"), ("啤酒", "饮料"), ("食品", "食品饮料"),
            ("医药", "医药生物"), ("医疗", "医药生物"), ("药", "医药生物"),
            ("新能源", "新能源"), ("光伏", "新能源"), ("锂电", "新能源"), ("电池", "新能源"),
            ("汽车", "汽车整车"), ("汽配", "汽车零部件"),
            ("科技", "科技"), ("软件", "科技"), ("信息", "科技"), ("数据", "科技"),
            ("通信", "通信"), ("芯片", "半导体"), ("半导体", "半导体"), ("电子", "电子"),
            ("地产", "房地产"), ("房产", "房地产"),
            ("电力", "电力"), ("能源", "能源"), ("煤炭", "煤炭"),
            ("建筑", "建筑"), ("建材", "建筑材料"), ("钢铁", "钢铁"), ("有色", "有色金属"), ("金属", "有色金属"),
            ("化工", "化工"), ("石化", "化工"),
            ("军工", "军工"), ("国防", "军工"),
            ("传媒", "传媒"), ("文旅", "文旅"), ("旅游", "文旅"), ("酒店", "文旅"),
            ("交通", "交通运输"), ("物流", "交通运输"), ("航空", "交通运输"), ("铁路", "交通运输"),
            ("家电", "家用电器"), ("家具", "轻工制造"),
            ("纺织", "纺织服装"), ("服装", "纺织服装"),
            ("农业", "农林牧渔"), ("牧", "农林牧渔"), ("渔", "农林牧渔"),
            ("环保", "环保"), ("水务", "环保"),
            ("机械", "机械设备"), ("装备", "机械设备"),
            ("零售", "商贸零售"), ("百货", "商贸零售"), ("连锁", "商贸零售"),
            ("港口", "交通运输"), ("航运", "交通运输"),
            ("游戏", "传媒"), ("影视", "传媒"),
            ("物业", "房地产"), ("园区", "房地产"),
            ("燃气", "公用事业"), ("公用", "公用事业"),
        ]

        for code, name in stock_names.items():
            if code in result:
                continue  # 已用硬编码映射
            matched = False
            for keyword, industry in keyword_rules:
                if keyword in name:
                    result[code] = industry
                    matched = True
                    break
            if not matched:
                result[code] = "其他"

        return result
