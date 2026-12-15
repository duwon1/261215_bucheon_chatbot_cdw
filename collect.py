"""행정안전부 '대한민국 공공서비스(혜택) 정보' API에서 혜택 전체를 수집해 data/gov24_services.json 으로 저장한다.

실행: python collect.py          (하루 1회 정도 실행하면 최신 상태를 유지할 수 있다)
필요: .env 의 DATA_GO_KR_KEY (공공데이터포털에서 발급한 일반 인증키)
"""
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://api.odcloud.kr/api/gov24/v3/serviceList"
OUT_PATH = Path(__file__).parent / "data" / "gov24_services.json"
BOKJIRO_PATH = Path(__file__).parent / "data" / "bokjiro_services.json"
# 한국사회보장정보원 복지서비스 목록 API (복지로) — 같은 인증키를 쓴다
BOKJIRO_CENTRAL = "https://apis.data.go.kr/B554287/NationalWelfareInformationsV001/NationalWelfarelistV001"
BOKJIRO_LOCAL = "https://apis.data.go.kr/B554287/LocalGovernmentWelfareInformations/LcgvWelfarelist"
BOKJIRO_ROWS = 500
PER_PAGE = 1000
RETRIES = 3


class AuthError(RuntimeError):
    """인증키가 틀렸거나 활용신청이 승인되지 않았을 때 (다시 시도해도 소용없다)."""


def clean(value, limit: int) -> str:
    """줄바꿈·공백을 정리하고 길이를 제한한다 (토큰과 파일 크기 절약)."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return text[:limit]


def normalize(row: dict) -> dict:
    """API 한 행을 챗봇이 쓰는 형식으로 바꾼다."""
    return {
        "id": row.get("서비스ID", ""),
        "name": clean(row.get("서비스명"), 100),
        "summary": clean(row.get("서비스목적요약"), 200),
        "target": clean(row.get("지원대상"), 300),
        "benefit": clean(row.get("지원내용"), 300),
        "how_to_apply": clean(row.get("신청방법"), 150),
        "deadline": clean(row.get("신청기한"), 100),
        "org": clean(row.get("소관기관명"), 60),
        "org_type": clean(row.get("소관기관유형"), 30),
        "category": clean(row.get("서비스분야"), 30),
        "user_type": clean(row.get("사용자구분"), 30),
        "support_type": clean(row.get("지원유형"), 30),
        "phone": clean(row.get("전화문의"), 40),
        "link": clean(row.get("상세조회URL"), 300),
        "updated": clean(row.get("수정일시"), 14),
        "views": int(row.get("조회수") or 0),
    }


def fetch_page(key: str, page: int) -> dict:
    url = f"{BASE_URL}?page={page}&perPage={PER_PAGE}&serviceKey={key}"
    last_error = None
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise AuthError("인증키가 올바르지 않거나 활용신청이 승인되지 않았어요.") from None
            last_error = e
            time.sleep(attempt * 2)
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            last_error = e
            time.sleep(attempt * 2)
    # 키가 오류 메시지에 섞여 출력되지 않도록 원인만 알린다
    raise RuntimeError(f"{page}페이지 수집 실패: {type(last_error).__name__}")


def _xml_page(url: str) -> ET.Element:
    last_error = None
    for attempt in range(1, RETRIES + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                root = ET.fromstring(resp.read())
            if root.findtext("resultCode") not in ("0", "00", None):
                raise RuntimeError("API 오류 응답")
            return root
        except (urllib.error.URLError, TimeoutError, ET.ParseError, RuntimeError) as e:
            last_error = e
            time.sleep(attempt * 2)
    raise RuntimeError(f"복지로 API 수집 실패: {type(last_error).__name__}")


def _bokjiro_item(el: ET.Element, central: bool) -> dict:
    t = lambda tag: clean(el.findtext(tag), 300)
    if central:
        org, org_type = t("jurMnofNm") + (" " + t("jurOrgNm") if t("jurOrgNm") else ""), "중앙행정기관"
        themes, life, how = t("intrsThemaArray"), "", ("온라인신청 가능" if el.findtext("onapPsbltYn") == "Y" else "")
        phone = t("rprsCtadr")
    else:
        sido, sgg = t("ctpvNm"), t("sggNm")
        org, org_type = (f"{sido} {sgg}".strip()), ("시군구" if sgg else "광역시도")
        themes, life, how, phone = t("intrsThemaNmArray"), t("lifeNmArray"), t("aplyMtdNm"), ""
    cycle, kind = t("sprtCycNm"), t("srvPvsnNm")
    return {
        "id": t("servId"), "name": clean(el.findtext("servNm"), 100), "summary": clean(el.findtext("servDgst"), 200),
        "target": clean(f"{life} {themes}", 300),                 # 검색에 쓰이도록 생애주기·관심주제를 넣는다
        "benefit": clean(f"{kind} {('(' + cycle + ')') if cycle else ''}", 100),
        "how_to_apply": how, "deadline": "", "org": org, "org_type": org_type,
        "category": themes.split(",")[0].strip()[:30], "user_type": life.split(",")[0].strip()[:30],
        "support_type": kind, "phone": phone, "link": clean(el.findtext("servDtlLink"), 300),
        "updated": clean(el.findtext("lastModYmd") or el.findtext("svcfrstRegTs"), 14),
        "views": int(el.findtext("inqNum") or 0), "source": "복지로",
    }


def collect_bokjiro(key: str, log=print, progress=None) -> list[dict]:
    items = []
    for label, base, central in (("중앙부처", BOKJIRO_CENTRAL, True), ("지자체", BOKJIRO_LOCAL, False)):
        start, span = (55, 5) if central else (60, 40)      # 전체 진행률에서 이 단계가 차지하는 구간(%)
        page, got = 1, 0
        while True:
            extra = "&callTp=L&srchKeyCode=003" if central else ""
            root = _xml_page(f"{base}?pageNo={page}&numOfRows={BOKJIRO_ROWS}{extra}&serviceKey={key}")
            rows = root.findall("servList")
            total = int(root.findtext("totalCount") or 0)
            items += [_bokjiro_item(r, central) for r in rows if r.findtext("servNm")]
            got += len(rows)
            log(f"복지로 {label} {page}페이지: {len(rows)}건 (누적 {got} / 전체 {total})")
            if progress:
                progress(start + span * min(got / max(total, 1), 1), f"복지로 {label} {got:,} / {total:,}건")
            if not rows or got >= total:
                break
            page += 1
    return items


def run(key: str, log=print, progress=None) -> bool:
    """수집 전체를 실행한다. 성공하면 True. (웹 서버의 '데이터 받기'와 python collect.py 가 같이 쓴다)
    키는 요청 주소에만 쓰고 로그·오류 메시지에는 넣지 않는다."""
    items, page, total = [], 1, None
    while True:
        body = fetch_page(key, page)
        total = body.get("totalCount", total)
        rows = body.get("data", [])
        items += [normalize(r) for r in rows if r.get("서비스명")]
        log(f"정부24 {page}페이지: {len(rows)}건 (누적 {len(items)} / 전체 {total})")
        if progress:
            progress(55 * min(len(items) / max(total or 1, 1), 1), f"정부24 {len(items):,} / {total or 0:,}건")
        if not rows or len(items) >= (total or 0) or len(rows) < PER_PAGE:
            break
        page += 1

    if not items:
        log("수집된 데이터가 없어 파일을 바꾸지 않았습니다. 인증키와 활용신청 상태를 확인하세요.")
        return False

    OUT_PATH.parent.mkdir(exist_ok=True)
    payload = {"collected_at": datetime.now().isoformat(timespec="seconds"),
               "source": "행정안전부_대한민국 공공서비스(혜택) 정보", "items": items}
    tmp = OUT_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT_PATH)   # 수집이 끝났을 때만 기존 파일을 교체한다
    log(f"저장 완료: {len(items)}건 → {OUT_PATH.name} ({OUT_PATH.stat().st_size / 1_000_000:.1f}MB)")

    # 복지로 API (실패해도 위 결과는 유지한다)
    try:
        bok = collect_bokjiro(key, log, progress)
        if bok:
            tmp = BOKJIRO_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps({"collected_at": payload["collected_at"], "source": "한국사회보장정보원_복지서비스(복지로)",
                                       "items": bok}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(BOKJIRO_PATH)
            log(f"저장 완료: {len(bok)}건 → {BOKJIRO_PATH.name}")
    except RuntimeError as e:
        log(f"복지로 수집은 건너뜀: {e}")
    return True


def main() -> int:
    key = os.getenv("DATA_GO_KR_KEY")
    if not key:
        print("DATA_GO_KR_KEY가 .env에 없습니다. 공공데이터포털 인증키를 설정하세요.")
        return 1
    try:
        return 0 if run(key) else 1
    except RuntimeError as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
