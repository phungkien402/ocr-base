"""Compress HSBA — giảm token gửi AI từ 33K → ~8K.

Logic:
1. Group lab values theo tên xét nghiệm (pH, Lactate, CK, ...)
2. Show trend: "tên_xn (N lần): val1→val2→val3 (đơn vị)"
3. Loại bỏ field rỗng ". ()"
4. Group thuốc theo tên (Meropenem, ...) — gộp timestamps thành range + tần suất

Input: text HSBA dạng prompt CDSS đang gửi
Output: text compressed
"""
from __future__ import annotations

import re
from collections import OrderedDict, defaultdict
from datetime import datetime


def parse_lab_lines(text: str) -> dict[str, list[tuple[str, str, str]]]:
    """Parse các dòng dạng '* TIMESTAMP: TÊN_XN: VALUE (UNIT)'.

    Return: {tên_xn: [(timestamp, value, unit), ...]}
    """
    labs: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    pattern = re.compile(
        r'^\*\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}):\s*([^:]+?):\s*(.+?)(?:\s*\(([^)]*)\))?\s*$'
    )
    for line in text.splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        ts, name, value, unit = m.groups()
        name = name.strip()
        value = value.strip()
        unit = (unit or "").strip()
        # Bỏ giá trị rỗng / placeholder
        if value in (".", "", "-"):
            continue
        labs[name].append((ts, value, unit))
    return labs


def compress_lab(labs: dict) -> str:
    """Format thành: 'tên (N lần, dd-dd/mm): v1→v2→v3 unit'."""
    out_lines = []
    for name, entries in sorted(labs.items()):
        if not entries:
            continue
        unit = entries[0][2]
        values = [e[1] for e in entries]
        n = len(values)
        if n == 1:
            out_lines.append(f"- {name}: {values[0]} {unit}".rstrip())
            continue
        # Range thời gian
        ts_first = entries[0][0][:10]
        ts_last = entries[-1][0][:10]
        date_range = ts_first if ts_first == ts_last else f"{ts_first}→{ts_last}"
        # Show max 6 values
        if n > 6:
            shown = values[:2] + ["..."] + values[-2:]
            trend = "→".join(shown)
        else:
            trend = "→".join(values)
        out_lines.append(f"- {name} ({n} lần, {date_range}): {trend} {unit}".rstrip())
    return "\n".join(out_lines)


def parse_med_lines(text: str) -> dict[str, list[tuple[str, str, str]]]:
    """Parse thuốc: '* TIMESTAMP: TÊN: SỐ_LƯỢNG ĐƠN_VỊ (CHỈ_DẪN)'."""
    meds: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    pattern = re.compile(
        r'^\*\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}):\s*([^:]+?):\s*(\d+\s+\S+)\s*\(([^)]*)\)\s*$'
    )
    for line in text.splitlines():
        m = pattern.match(line.strip())
        if not m:
            continue
        ts, name, qty, note = m.groups()
        meds[name.strip()].append((ts, qty.strip(), note.strip()))
    return meds


def compress_meds(meds: dict) -> str:
    """Group thuốc: tên + tổng liều + ngày dùng + chỉ dẫn unique."""
    out_lines = []
    for name, entries in sorted(meds.items()):
        if not entries:
            continue
        n = len(entries)
        ts_first = entries[0][0][:10]
        ts_last = entries[-1][0][:10]
        date_range = ts_first if ts_first == ts_last else f"{ts_first}→{ts_last}"
        # Liều tiêu biểu
        qty_first = entries[0][1]
        notes = list({e[2] for e in entries if e[2]})[:2]   # unique, take 2
        note_str = "; ".join(notes)[:80]
        out_lines.append(f"- {name}: {n} liều ({qty_first}/lần) {date_range}. {note_str}")
    return "\n".join(out_lines)


def extract_section(text: str, header: str) -> str:
    """Trích nội dung 1 section, ranh giới là header khác hoặc EOF."""
    pattern = re.compile(rf"{re.escape(header)}(.*?)(?=\n[A-ZĐ][^\n]+:\s*\n|\Z)", re.DOTALL)
    m = pattern.search(text)
    return m.group(1).strip() if m else ""


def compress_hsba(raw: str) -> str:
    """Main entry — input HSBA full, output compressed."""
    # Tách các section bằng heading
    sections = {}
    for header in (
        "Thông tin bệnh nhân:",
        "Kết quả khám bệnh",
        "Kết quả xét nghiệm máu",
        "Kết quả CĐHA:",
        "Phẫu thuật/thủ thuật đã chỉ định:",
        "Thuốc đã chỉ định:",
    ):
        sections[header] = extract_section(raw, header)

    out = []

    # 1. BN info (giữ nguyên)
    if sections["Thông tin bệnh nhân:"]:
        out.append("**Bệnh nhân:**")
        out.append(sections["Thông tin bệnh nhân:"])

    # 2. Khám bệnh (giữ nguyên)
    if sections["Kết quả khám bệnh"]:
        out.append("\n**Khám:**")
        out.append(sections["Kết quả khám bệnh"])

    # 3. Lab — COMPRESS HEAVY
    if sections["Kết quả xét nghiệm máu"]:
        labs = parse_lab_lines(sections["Kết quả xét nghiệm máu"])
        if labs:
            out.append("\n**Xét nghiệm (trend theo thời gian):**")
            out.append(compress_lab(labs))

    # 4. CĐHA (giữ nguyên — ít)
    if sections["Kết quả CĐHA:"]:
        out.append("\n**CĐHA:**")
        out.append(sections["Kết quả CĐHA:"])

    # 5. Thủ thuật (giữ nguyên)
    if sections["Phẫu thuật/thủ thuật đã chỉ định:"]:
        out.append("\n**Thủ thuật:**")
        out.append(sections["Phẫu thuật/thủ thuật đã chỉ định:"])

    # 6. Thuốc — COMPRESS
    if sections["Thuốc đã chỉ định:"]:
        meds = parse_med_lines(sections["Thuốc đã chỉ định:"])
        if meds:
            out.append("\n**Thuốc:**")
            out.append(compress_meds(meds))

    return "\n".join(out)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python compress_hsba.py <input.txt>")
        sys.exit(1)
    with open(sys.argv[1], encoding="utf-8") as f:
        raw = f.read()
    compressed = compress_hsba(raw)
    print(compressed)

    print(f"\n---", file=sys.stderr)
    print(f"Original chars: {len(raw)}", file=sys.stderr)
    print(f"Compressed chars: {len(compressed)}", file=sys.stderr)
    print(f"Ratio: {len(compressed)/len(raw)*100:.1f}%", file=sys.stderr)
