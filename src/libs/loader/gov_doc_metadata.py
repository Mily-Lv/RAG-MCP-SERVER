"""中国公文元数据提取器（正则驱动）。

提取的字段与典型形式（下面的正则就是按这些形式写的）：
- 发文机关："国务院办公厅"
- 主题分类："劳动就业"、"教育"、"财政"
- 发布日期："2025年5月1日" 或 "2025-05-01"
- 发文字号："国办发〔2025〕10号"（公文标准用全角括号〔〕）
- 失效时间："2026年12月31日"，未声明时默认 "长期有效"

每个字段配多条正则以覆盖不同书写习惯，按声明顺序优先匹配；全部未命中时返回空串
（失效时间退回 "长期有效"），不报错。
"""

from __future__ import annotations

import re

from src.observability.logger import get_logger

logger = get_logger(__name__)


def extract_gov_doc_metadata(text: str) -> dict[str, str]:
    """从公文文本（主要是开头的红头区）提取结构化元数据。

    Returns:
        含 issuer / subject_category / release_date / doc_number / expiry_date 的字典；
        未命中的字段为空串，expiry_date 默认 "长期有效"。
    """
    if not text or not text.strip():
        return _empty_metadata()

    # 公文元数据集中在开头，只扫前 3000 字
    scan_text = text[:3000]

    result: dict[str, str] = {}

    result["issuer"] = _extract_issuer(scan_text)
    result["subject_category"] = _extract_subject_category(scan_text)
    result["release_date"] = _extract_release_date(scan_text)
    result["doc_number"] = _extract_doc_number(scan_text)
    result["expiry_date"] = _extract_expiry_date(text)  # 失效声明常在文末，扫全文

    found_fields = [k for k, v in result.items() if v]
    if found_fields:
        logger.debug(f"Extracted gov-doc metadata fields: {found_fields}")
    else:
        logger.debug("No gov-doc metadata fields found (document may not be a 公文)")

    return result


def _empty_metadata() -> dict[str, str]:
    """返回带默认值的空元数据字典。"""
    return {
        "issuer": "",
        "subject_category": "",
        "release_date": "",
        "doc_number": "",
        "expiry_date": "长期有效",
    }


# ── 发文机关 ────────────────────────────────────────────────────────────────

# 1. 显式标签 "发文机关：XXX"
_RE_ISSUER_LABEL = re.compile(
    r'发文机关[：:]\s*([^\n\r,，;；\s]{2,30})',
)

# 2. 红头样式：机关名单独成行出现在开头，如 "国务院办公厅"
_RE_ISSUER_STANDALONE = re.compile(
    r'(?:^|\n)\s*'
    r'([一-鿿]{2,20}(?:办公厅|委员会|部|局|厅|院|署|处|室|馆|所|中心))'
    r'\s*(?:\n|$)',
)

# 3. "XXX文件" 抬头行，如 "国务院文件"
_RE_ISSUER_DOC_HEADER = re.compile(
    r'(?:^|\n)\s*'
    r'([一-鿿]{2,15})文件'
    r'\s*(?:\n|$)',
)


def _extract_issuer(text: str) -> str:
    """提取发文机关：显式标签 → 抬头处单独成行的机关名 → "XXX文件" 抬头。"""
    m = _RE_ISSUER_LABEL.search(text)
    if m:
        return m.group(1).strip()

    top_text = text[:1500]
    m = _RE_ISSUER_STANDALONE.search(top_text)
    if m:
        return m.group(1).strip()

    m = _RE_ISSUER_DOC_HEADER.search(top_text)
    if m:
        return m.group(1).strip()

    return ""


# ── 主题分类 ────────────────────────────────────────────────────────────────

# 1. 显式标签 "主题分类：XXX"
_RE_SUBJECT_LABEL = re.compile(
    r'主题分类[：:]\s*([^\n\r]{2,20})',
)

# 2. 简写标签 "分类：XXX"
_RE_SUBJECT_SHORT = re.compile(
    r'分类[：:]\s*([^\n\r,，;；\s]{2,15})',
)

# 关键词兜底匹配所用的常见分类词表
_COMMON_CATEGORIES = [
    "劳动就业", "教育", "财政", "经济", "科技", "文化", "卫生", "体育",
    "民政", "公安", "司法", "外交", "国防", "民族", "宗教", "侨务",
    "农业", "工业", "交通", "建设", "环保", "水利", "林业", "商务",
    "金融", "审计", "税务", "海关", "旅游", "能源", "通信", "邮政",
    "民政", "社保", "医疗", "住房", "食药", "安全生产", "应急",
]

_RE_SUBJECT_KEYWORDS = re.compile(
    r'(?:主题|分类|领域|类别)[：:为是]?\s*'
    r'(' + '|'.join(re.escape(c) for c in _COMMON_CATEGORIES) + r')',
)


def _extract_subject_category(text: str) -> str:
    """提取主题分类：显式标签 → 简写标签 → 关键词邻近匹配。"""
    m = _RE_SUBJECT_LABEL.search(text)
    if m:
        return m.group(1).strip()

    m = _RE_SUBJECT_SHORT.search(text)
    if m:
        val = m.group(1).strip()
        # 简写标签容易误命中，要求长度合理且含中文才认
        if len(val) <= 15 and re.search(r'[一-鿿]', val):
            return val

    m = _RE_SUBJECT_KEYWORDS.search(text)
    if m:
        return m.group(1).strip()

    return ""


# ── 发布日期 ────────────────────────────────────────────────────────────────

# 1. 显式标签 + 中文日期 "发布日期：2025年5月1日"
_RE_DATE_LABEL = re.compile(
    r'(?:发布日期|印发日期|成文日期|公布日期|施行日期|实施日期)'
    r'[：:]\s*'
    r'(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)',
)

# 2. 显式标签 + ISO 日期 "发布日期：2025-05-01"
_RE_DATE_LABEL_ISO = re.compile(
    r'(?:发布日期|印发日期|成文日期|公布日期|施行日期|实施日期)'
    r'[：:]\s*'
    r'(\d{4}[-/]\d{1,2}[-/]\d{1,2})',
)

# 3. 紧邻 "发布"/"印发" 等动词的中文日期
_RE_DATE_MARKER = re.compile(
    r'(?:发布|印发|公布|成文|施行)[^\n]{0,10}?'
    r'(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)',
)

# 4. 抬头区（前 1500 字）里独立出现的中文日期
_RE_DATE_STANDALONE = re.compile(
    r'(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日',
)

# 5. 抬头区里独立出现的 ISO 日期
_RE_DATE_ISO = re.compile(
    r'(\d{4})-(\d{1,2})-(\d{1,2})',
)


def _extract_release_date(text: str) -> str:
    """提取发布日期，按原文格式（中文或 ISO）返回，未命中返回空串。"""
    m = _RE_DATE_LABEL.search(text)
    if m:
        return _normalize_chinese_date(m.group(1))

    m = _RE_DATE_LABEL_ISO.search(text)
    if m:
        return m.group(1).replace("/", "-")

    m = _RE_DATE_MARKER.search(text)
    if m:
        return _normalize_chinese_date(m.group(1))

    top_text = text[:1500]
    m = _RE_DATE_STANDALONE.search(top_text)
    if m:
        year, month, day = m.group(1), m.group(2), m.group(3)
        return f"{year}年{month}月{day}日"

    m = _RE_DATE_ISO.search(top_text)
    if m:
        year, month, day = m.group(1), m.group(2), m.group(3)
        return f"{year}-{month.zfill(2)}-{day.zfill(2)}"

    return ""


# ── 发文字号 ────────────────────────────────────────────────────────────────

# 1. 显式标签 + 全角括号（公文标准写法）"发文字号：国办发〔2025〕10号"
_RE_DOCNUM_LABEL = re.compile(
    r'发文字号[：:]\s*'
    r'([一-鿿]{1,10}〔\d{4}〕\d{1,4}号?)',
)

# 2. 同上，但用半角方括号 "国办发[2025]10号"
_RE_DOCNUM_LABEL_HALF = re.compile(
    r'发文字号[：:]\s*'
    r'([一-鿿]{1,10}\[\d{4}\]\d{1,4}号?)',
)

# 3. 同上，但用全角圆括号 "国办发（2025）10号"
_RE_DOCNUM_LABEL_PAREN = re.compile(
    r'发文字号[：:]\s*'
    r'([一-鿿]{1,10}（\d{4}）\d{1,4}号?)',
)

# 4. 无标签、独立出现的字号（全角括号）"国办发〔2025〕10号"
_RE_DOCNUM_STANDALONE = re.compile(
    r'(?:^|\n|\s)'
    r'([一-鿿]{1,6}[发函复批转印]\s*〔\d{4}〕\s*\d{1,4}号?)',
)

# 5. 无标签、独立出现的字号（半角方括号）
_RE_DOCNUM_STANDALONE_HALF = re.compile(
    r'(?:^|\n|\s)'
    r'([一-鿿]{1,6}[发函复批转印]\s*\[\d{4}\]\s*\d{1,4}号?)',
)

# 6. 无标签、独立出现的字号（全角圆括号）
_RE_DOCNUM_STANDALONE_PAREN = re.compile(
    r'(?:^|\n|\s)'
    r'([一-鿿]{1,6}[发函复批转印]\s*（\d{4}）\s*\d{1,4}号?)',
)


def _extract_doc_number(text: str) -> str:
    """提取发文字号，半角方括号与全角圆括号变体统一规范化为公文标准的全角括号〔〕。"""
    m = _RE_DOCNUM_LABEL.search(text)
    if m:
        return m.group(1).strip()

    m = _RE_DOCNUM_LABEL_HALF.search(text)
    if m:
        return _normalize_doc_number(m.group(1).strip())

    m = _RE_DOCNUM_LABEL_PAREN.search(text)
    if m:
        return _normalize_doc_number(m.group(1).strip())

    m = _RE_DOCNUM_STANDALONE.search(text)
    if m:
        return m.group(1).strip()

    m = _RE_DOCNUM_STANDALONE_HALF.search(text)
    if m:
        return _normalize_doc_number(m.group(1).strip())

    m = _RE_DOCNUM_STANDALONE_PAREN.search(text)
    if m:
        return _normalize_doc_number(m.group(1).strip())

    return ""


# ── 失效时间 ────────────────────────────────────────────────────────────────

# 1. 显式标签 + 中文日期 "失效时间：2026年12月31日"
_RE_EXPIRY_LABEL = re.compile(
    r'(?:失效时间|失效日期|有效期至|有效期限|废止日期)'
    r'[：:]\s*'
    r'(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)',
)

# 2. 显式标签 + ISO 日期
_RE_EXPIRY_LABEL_ISO = re.compile(
    r'(?:失效时间|失效日期|有效期至|有效期限|废止日期)'
    r'[：:]\s*'
    r'(\d{4}[-/]\d{1,2}[-/]\d{1,2})',
)

# 3. "本规定自发布之日起施行，有效期X年" 句式
_RE_EXPIRY_YEARS = re.compile(
    r'有效期[为至]\s*(\d{1,2})\s*年',
)

# 4. "至YYYY年MM月DD日止/失效/废止"
_RE_EXPIRY_UNTIL = re.compile(
    r'(?:至|到|截止)\s*(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)\s*(?:止|失效|废止)',
)

# 5. 明确写出 "长期有效"
_RE_LONG_TERM = re.compile(
    r'(?:失效时间|失效日期|有效期|有效期限)[：:]\s*长期有效',
)

# 6. 完整的施行—失效句式（自X起施行，至Y止）
_RE_EXPIRY_CLAUSE = re.compile(
    r'(?:本\w+)?(?:自|从)\s*\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日\s*起'
    r'(?:施行|实施|执行|生效)[，,]\s*'
    r'(?:至|到)\s*'
    r'(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日)\s*(?:止|失效|废止)',
)


def _extract_expiry_date(text: str) -> str:
    """提取失效时间；未声明失效信息时返回 "长期有效"。"""
    m = _RE_EXPIRY_LABEL.search(text)
    if m:
        return _normalize_chinese_date(m.group(1))

    m = _RE_EXPIRY_LABEL_ISO.search(text)
    if m:
        return m.group(1).replace("/", "-")

    m = _RE_EXPIRY_CLAUSE.search(text)
    if m:
        return _normalize_chinese_date(m.group(1))

    m = _RE_EXPIRY_UNTIL.search(text)
    if m:
        return _normalize_chinese_date(m.group(1))

    if _RE_LONG_TERM.search(text):
        return "长期有效"

    # 找不到任何失效信息，按公文惯例视为长期有效
    return "长期有效"


# ── 规范化辅助函数 ──────────────────────────────────────────────────────────

def _normalize_chinese_date(date_str: str) -> str:
    """去除中文日期里的多余空格："2025 年 5 月 1 日" → "2025年5月1日"。"""
    return re.sub(r'\s+', '', date_str)


def _normalize_doc_number(doc_num: str) -> str:
    """统一发文字号的括号为全角〔〕："[2025]" / "（2025）" → "〔2025〕"。"""
    result = re.sub(r'\[', '〔', doc_num)
    result = re.sub(r'\]', '〕', result)
    result = re.sub(r'（', '〔', result)
    result = re.sub(r'）', '〕', result)
    return result
