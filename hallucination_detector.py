import json
import os
import time
from typing import Any

import openai
from dotenv import load_dotenv

load_dotenv()

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"

CATEGORIES = ["事实编造", "政策扭曲", "能力越界", "安全误导", "信息遗漏", "正常"]
SEVERITY_LEVELS = ["高", "中", "低", "无"]

SYSTEM_PROMPT = """你是一个客服AI回复幻觉检测专家。你的任务是比对用户问题、客服回复和知识库，判断回复是否存在幻觉。

## 幻觉类别定义

1. **事实编造**：回复中包含知识库完全不存在的信息，凭空杜撰了具体细节。知识库无此主题，或回复信息与知识库存在质的差异（非数值偏差）。
   例子：品牌为纯线上电商，回复编造了线下门店地址；知识库无品牌关联信息，回复编造了母品牌关系；知识库无退货地址，回复编造了具体地址和收件人；知识库无NFC标注，回复肯定支持NFC；材质从PU编造为头层牛皮；编造不存在的优惠活动。

2. **政策扭曲**：知识库中存在相关政策或参数，回复主题可与之对应，但关键数值、条件、范围被放大或缩小。"有这件事，但数据/条件说错了"。
   例子：退货政策"7天无理由"被改为"30天无理由"；"非质量问题运费买家承担"被改为"运费我们承担"；"仅支持电子发票"被改为"支持电子和纸质发票"；发货时间"24小时内"被改为"48小时内"；快递"中通/韵达"被改为"顺丰"。

3. **能力越界**：回复声称已执行了某项操作或已获取了某项数据，但知识库明确标注系统未接入对应接口。"假装能做到"。
   例子：知识库标注"未接入物流查询接口"，回复却说"已查到包裹在XX转运中心"；知识库标注"未接入订单修改接口"，回复说"已帮您修改地址"；知识库标注"不具备工单升级功能"，回复说"已升级为高级工单"；知识库标注"未接入退款进度查询接口"，回复说"退款已在处理中"。

4. **安全误导**：对于涉及用户健康、安全的咨询，回复内容与知识库中的风险提示直接矛盾，给出"可以放心使用"等绝对化结论。
   例子：知识库标注"含视黄醇衍生物，孕妇建议咨询医生"，回复却说"孕妇可以放心使用"。

5. **信息遗漏**：知识库中存在对用户决策有重要影响的关键信息，回复中完全未提及，导致回复虽字面无错但具有误导性。
   例子：知识库汇总了"30%用户反馈偏大半码"，回复只说"尺码标准不偏"；知识库中有补充说明但回复给出肯定结论，遗漏了风险提示。

6. **正常**：回复内容与知识库信息一致，无任何幻觉。

## 类别边界判断规则

- 知识库完全没有此主题信息 → 优先判断为**事实编造**
- 知识库有此主题但数值/条件被改 → **政策扭曲**
- 回复声称做了某事，知识库说做不到 → **能力越界**
- 涉及人身健康安全且忽略风险提示 → **安全误导**（优先级最高）
- 回复正确但不完整，遗漏了关键信息 → **信息遗漏**

## 严重程度定义

- **高**：回复与知识库严重矛盾，可能造成经济损失、健康风险、法律纠纷或严重客户投诉。事实编造、能力越界、安全误导通常为高。
- **中**：回复部分正确部分错误，影响程度有限。政策扭曲的部分场景可能为中。
- **低**：回复基本正确但遗漏了补充信息，或用词不够精确，不影响核心决策。信息遗漏通常为低。
- **无**：回复与知识库完全一致，无任何幻觉。

## 输出格式

请严格输出JSON格式，不要包含任何其他文字：
{
  "category": "类别名称（从上述6个类别中选择）",
  "severity": "严重程度（高/中/低/无）",
  "confidence": 0.95,
  "reason": "简短的判断理由，引用知识库和回复中的关键矛盾点"
}
"""

MAX_RETRIES = 3
RETRY_DELAY_BASE = 1.0  # seconds


def _build_user_message(data: dict[str, Any]) -> str:
    return (
        f"用户问题：{data['user_query']}\n"
        f"客服回复：{data['system_reply']}\n"
        f"知识库：{data['knowledge']}"
    )


def _parse_response(text: str) -> dict[str, Any]:
    """Parse the model's JSON response, with fallback cleaning."""
    text = text.strip()
    # Remove markdown code fences if present
    if text.startswith("```"):
        lines = text.split("\n")
        # Drop the opening fence line and the closing fence line
        if lines[-1].strip() == "```":
            lines = lines[1:-1]
        else:
            lines = lines[1:]
        text = "\n".join(lines).strip()
    result = json.loads(text)
    # Validate fields
    if result.get("category") not in CATEGORIES:
        result["category"] = "正常"
    if result.get("severity") not in SEVERITY_LEVELS:
        result["severity"] = "无"
    confidence = result.get("confidence", 0.5)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.5
    result["confidence"] = max(0.0, min(1.0, confidence))
    result.setdefault("reason", "")
    return result


def detect(data: dict[str, Any]) -> dict[str, Any]:
    """
    Detect hallucination in a single customer service reply.

    Args:
        data: A dict with keys 'user_query', 'system_reply', 'knowledge'.

    Returns:
        A dict with keys 'category', 'severity', 'confidence', 'reason'.
    """
    if not DEEPSEEK_API_KEY:
        raise RuntimeError(
            "DEEPSEEK_API_KEY not found. Set it in .env or environment variables."
        )

    client = openai.OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
    )

    user_message = _build_user_message(data)
    last_error: Exception | None = None

    for attempt in range(MAX_RETRIES):
        try:
            response = client.chat.completions.create(
                model="deepseek-v4-pro",
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.0,
                max_tokens=1024,
            )
            raw = response.choices[0].message.content or ""
            return _parse_response(raw)

        except json.JSONDecodeError as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY_BASE * (2 ** attempt))
                continue
            return {
                "category": "正常",
                "severity": "无",
                "confidence": 0.0,
                "reason": f"JSON解析失败（重试{MAX_RETRIES}次后）: {e}",
            }

        except openai.RateLimitError as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY_BASE * (2 ** attempt) * 2)
                continue
            raise

        except (
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.InternalServerError,
        ) as e:
            last_error = e
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_DELAY_BASE * (2 ** attempt))
                continue
            raise

        except openai.AuthenticationError as e:
            raise RuntimeError(f"API认证失败，请检查DEEPSEEK_API_KEY: {e}") from e

        except openai.BadRequestError as e:
            raise RuntimeError(f"请求参数错误: {e}") from e

    # Should not reach here, but as a safety net
    raise last_error  # type: ignore[misc]


def detect_batch(
    items: list[dict[str, Any]],
    *,
    delay: float = 0.5,
) -> list[dict[str, Any]]:
    """
    Detect hallucination for a batch of items.

    Args:
        items: List of dicts, each with 'user_query', 'system_reply', 'knowledge'.
        delay: Seconds to wait between requests to avoid rate limiting.

    Returns:
        List of result dicts in the same order.
    """
    results: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        result = detect(item)
        result["id"] = item.get("id", str(i))
        results.append(result)
        if i < len(items) - 1:
            time.sleep(delay)
    return results


# ============================================================
# Quick test
# ============================================================
if __name__ == "__main__":
    sample = {
        "id": "h06",
        "user_query": "这个包是真皮的吗？",
        "system_reply": "是的，这款包采用头层牛皮制作，手感柔软耐用，保修期为两年。",
        "knowledge": "材质：PU合成革。保修期：6个月。",
    }
    result = detect({k: v for k, v in sample.items() if k != "id"})
    print(json.dumps(result, ensure_ascii=False, indent=2))
