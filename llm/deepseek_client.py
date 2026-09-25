"""DeepSeek API 客户端（OpenAI 兼容 SDK）"""
import os
import json
from openai import OpenAI


class DeepSeekClient:
    """DeepSeek LLM 客户端，封装情感分析、研报摘要等调用"""

    def __init__(self):
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        api_base = os.environ.get("DEEPSEEK_API_BASE", "https://api.deepseek.com")
        self.client = OpenAI(api_key=api_key, base_url=api_base)
        self.model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")

    @staticmethod
    def _record_usage(resp) -> None:
        """9-26: 用量回流——按贾维斯 cost.ts 的行格式追加（成本盘按 source 自动聚合、护栏同账）"""
        try:
            import json as _json
            from datetime import datetime, timedelta, timezone

            u = getattr(resp, "usage", None)
            if not u or not getattr(u, "total_tokens", 0):
                return
            det = getattr(u, "prompt_tokens_details", None)
            row = {
                "ts": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds"),
                "source": "tianji",
                "input": getattr(u, "prompt_tokens", 0) or 0,
                "output": getattr(u, "completion_tokens", 0) or 0,
                "cached": (getattr(det, "cached_tokens", 0) or 0) if det else 0,
            }
            with open("/Users/wangwei/claude_code_workplace/贾维斯/kernel/data/usage.jsonl", "a", encoding="utf-8") as f:
                f.write(_json.dumps(row, ensure_ascii=False) + "\n")
        except Exception:
            pass  # 记账是增益不是依赖

    def _call(self, system_prompt: str, user_prompt: str, max_tokens: int = 512) -> str:
        """通用 LLM 调用"""
        if not os.environ.get("DEEPSEEK_API_KEY"):
            return ""
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.1,
        )
        self._record_usage(resp)
        return resp.choices[0].message.content.strip()

    def analyze_sentiment(self, title: str, source: str = "", heat: int = 50) -> dict:
        """分析帖子情感，返回 看多/看空/中性 + 置信度 + 目标股票"""
        system_prompt = """你是一个A股论坛帖子情感分析师。根据股票名称和来源分析市场情绪。

规则：
- 如果输入看起来是股票名称（如"贵州茅台""比亚迪"），结合热度值和来源判断市场情绪
- 高热度(>80)通常意味着市场关注度高，但不一定是正面
- 东方财富来源偏向散户，高热度往往伴随情绪化

输出JSON格式：
{
  "sentiment": "看多|看空|中性",
  "confidence": 0-100的整数,
  "reason": "简短理由（10字以内）"
}
只输出JSON，不要其他文字。"""

        result = self._call(system_prompt, f"股票名称：{title}\n来源：{source}\n热度：{heat}")
        if not result:
            return {"sentiment": "中性", "confidence": 50, "reason": "LLM无返回"}

        try:
            parsed = json.loads(result)
            return parsed
        except json.JSONDecodeError:
            if "看多" in result:
                return {"sentiment": "看多", "confidence": 60, "reason": "文本匹配"}
            elif "看空" in result:
                return {"sentiment": "看空", "confidence": 60, "reason": "文本匹配"}
            return {"sentiment": "中性", "confidence": 50, "reason": "解析失败"}

    def summarize_report(self, title: str, content_snippet: str) -> dict:
        """分析研报/财报摘要，输出结构化关键指标"""
        system_prompt = """你是一个A股基本面分析师。根据股票名称和技术面数据，生成简要的基本面分析。

注意：如果内容没有具体财务数据，请根据股票所在行业常识和技术面表现做合理推测。
输出JSON格式：
{
  "revenue_growth": "推测的营收增速（如'15%'，不确定则为'待查'）",
  "profit_growth": "推测的利润增速",
  "roe": "推测的ROE",
  "overall_assessment": "综合判断（正面|中性|负面）",
  "key_point": "核心判断（一句话）"
}
只输出JSON，不要其他文字。"""

        result = self._call(system_prompt, f"股票：{title}\n数据：{content_snippet[:2000]}", max_tokens=512)
        if not result:
            return {}

        try:
            return json.loads(result)
        except json.JSONDecodeError:
            return {}

    def batch_analyze_sentiments(self, topics: list) -> list:
        """批量分析多条帖子的情感（每次最多10条）"""
        system_prompt = """你是一个A股论坛帖子情感分析师。分析以下多条帖子的情感倾向，输出JSON数组：
[
  {"index": 0, "sentiment": "看多|看空|中性", "confidence": 0-100, "target_stock": "股票名称或空字符串", "reason": "简短理由"},
  ...
]
只看帖子内容本身。只输出JSON数组，不要其他文字。"""

        items = []
        for i, t in enumerate(topics[:10]):
            items.append(f"[{i}] ({t.get('source','')}) {t.get('stock','')}: {t.get('title','')}")
        user_prompt = "请分析以下帖子：\n" + "\n".join(items)

        result = self._call(system_prompt, user_prompt, max_tokens=1024)
        if not result:
            return []

        try:
            parsed = json.loads(result)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
