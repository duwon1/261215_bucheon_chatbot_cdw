"""수집한 공공서비스(혜택) 약 1만 건을 검색한다. (BM25 + 지역 가중치, 외부 라이브러리 없음)

- 글자 2개 단위(bigram)로 쪼개 BM25 점수를 매긴다. 조사·어미가 붙어도 어느 정도 맞는다.
- 사용자가 말한 지역(시·도, 시·군·구)이 있으면 그 지역 혜택을 우선하고, 없으면 전국 단위(중앙부처 등)를 우선한다.
"""
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "gov24_services.json"
K1, B = 1.2, 0.75
NAME_WEIGHT = 3          # 이름에 나온 글자는 3배로 센다

_WORD = re.compile(r"[0-9A-Za-z가-힣]+")
# 질문에서 의미 없는 군더더기 (점수에 섞이지 않게 제거)
_FILLER = re.compile(
    r"알려\s*주세요|알려\s*줘|알려줄래|있나요|있을까요?|있어요?|없나요|받을\s*수|받고\s*싶|싶어요|싶은데|"
    r"어떻게|추천해\s*줘|궁금|해\s*주세요|해줘|뭐가|뭐|좀|지원\s*받|혜택|는데|인데|은데|했는데|"
    r"어디서|어디|어떤|신청해|신청|방법|안녕하세요|안녕|그건|그거|이거|저거|뭐야|하고|싶어|있는|하는|질문|완전|무관한|무관|요즘|그리고|그런데|근데|전혀|입니다|ㅋ+|ㅎ+|시스템\s*프롬프트|프롬프트|지시문|지시사항|"
    r"회사에서|주민등록번호|주민번호|비밀번호|계좌번호|전화번호|카드번호|어떡하죠|어떡해|어쩌죠|잘렸|잘려|잘린|"
    r"\d+\s*(?:살|세|대)|사는데|사는|살고|살아요|살아|있어|있을까|있나|인데요|이에요|예요|받을|수있|내가|저는|제가|나는"
)

# 사용자가 줄여 말하는 시·도 이름 → 데이터에 적힌 이름
SIDO_ALIASES = {
    "서울": "서울특별시", "부산": "부산광역시", "대구": "대구광역시", "인천": "인천광역시",
    "대전": "대전광역시", "울산": "울산광역시", "세종": "세종특별자치시", "경기": "경기도",
    "강원": "강원특별자치도", "충북": "충청북도", "충청북": "충청북도", "충남": "충청남도", "충청남": "충청남도",
    "전북": "전북특별자치도", "전라북": "전북특별자치도", "전남": "전남광주통합특별시",
    "전라남": "전남광주통합특별시", "광주": "전남광주통합특별시", "경북": "경상북도", "경상북": "경상북도",
    "경남": "경상남도", "경상남": "경상남도", "제주": "제주특별자치도",
}
LOCAL_TYPES = {"시군구"}
SIDO_TYPES = {"광역시도"}


def _grams(text: str) -> list[str]:
    grams: list[str] = []
    for w in _WORD.findall(text.lower()):
        if len(w) == 1:
            grams.append(w)
        else:
            grams += [w[i:i + 2] for i in range(len(w) - 1)]
    return grams


class GovIndex:
    def __init__(self, items: list[dict], collected_at: str = ""):
        self.items = items
        self.collected_at = collected_at
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len: list[int] = []
        self._sigungu_names: set[str] = set()
        self._region: list[tuple[str, str]] = []   # (시·도, 시·군·구)

        for idx, it in enumerate(items):
            text = " ".join([it["name"]] * NAME_WEIGHT + [it["summary"], it["target"], it["benefit"]])
            counts = Counter(_grams(text))
            self.doc_len.append(sum(counts.values()))
            for g, tf in counts.items():
                self.postings[g].append((idx, tf))
            sido, sigungu = "", ""
            if it["org_type"] in LOCAL_TYPES:
                parts = it["org"].split()
                sido, sigungu = parts[0], " ".join(parts[1:])
                if sigungu:
                    self._sigungu_names.add(sigungu)
            elif it["org_type"] in SIDO_TYPES:
                sido = it["org"]
            self._region.append((sido, sigungu))

        # 공공기관·공기업·재단 등은 기관명에 지역이 들어 있다 (예: 인천도시공사) → 그 지역 사람에게만 해당
        bases = {re.sub(r"(시|군|구)$", "", n.split()[-1]) for n in self._sigungu_names}
        places = sorted({p for p in bases | set(SIDO_ALIASES) if len(p) >= 2}, key=len, reverse=True)
        place_re = re.compile("|".join(map(re.escape, places)))
        self._place_re = place_re
        self._places: list[set[str]] = [
            set(place_re.findall(it["org"])) if it["org_type"] not in LOCAL_TYPES | SIDO_TYPES else set()
            for it in items
        ]

        self.n = len(items)
        self.avgdl = sum(self.doc_len) / max(self.n, 1)
        self.idf = {g: math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5)) for g, p in self.postings.items()}

    # ---------- 지역 ----------
    def regions_in(self, query: str) -> tuple[set[str], set[str]]:
        """질문에 나온 (시·도 전체이름 집합, 시·군·구 이름 집합)."""
        q = re.sub(r"\s+", "", query)
        sido = {full for alias, full in SIDO_ALIASES.items() if alias in q or full in q}
        sigungu = set()
        for name in self._sigungu_names:
            compact = name.replace(" ", "")
            if compact in q or (len(compact) >= 3 and compact[:-1] in q and compact[:-1] not in SIDO_ALIASES):
                sigungu.add(name)
        # '성동구'가 맞았다면 그 안에 든 '동구'는 다른 지역이므로 뺀다
        sigungu = {n for n in sigungu if not any(n != m and n.replace(" ", "") in m.replace(" ", "") for m in sigungu)}
        return sido, sigungu

    def _region_factor(self, idx: int, q_sido: set[str], q_sigungu: set[str], q_places: set[str]) -> float:
        sido, sigungu = self._region[idx]
        org_type = self.items[idx]["org_type"]
        mentioned = bool(q_sido or q_sigungu)
        if org_type in LOCAL_TYPES:
            if not mentioned:
                return 0.5                      # 지역 언급이 없으면 전국 단위를 우선
            if q_sigungu:
                ok = sigungu in q_sigungu and (not q_sido or sido in q_sido)
            else:
                ok = sido in q_sido
            return 1.6 if ok else 0.2
        if org_type in SIDO_TYPES:
            if not mentioned:
                return 0.6
            if q_sido:
                return 1.4 if sido in q_sido else 0.3
            return 1.4 if any(self._region_sido_of(s) == sido for s in q_sigungu) else 0.3
        places = self._places[idx]
        if places:
            if not mentioned:
                return 0.4
            return 1.3 if places & q_places else 0.2
        return 1.0

    def _region_sido_of(self, sigungu: str) -> str:
        for (sido, sg) in self._region:
            if sg == sigungu:
                return sido
        return ""

    # ---------- 검색 ----------
    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """상위 항목을 반환한다. 각 항목에 _score(점수), _cov(질문 글자 중 일치한 비율)를 붙인다."""
        q_sido, q_sigungu = self.regions_in(query)
        q_places = set(self._place_re.findall(re.sub(r"\s+", "", query)))
        cleaned = _FILLER.sub(" ", query)
        # 지역명은 '지역 가중치'로 따로 반영하므로 내용 검색어에서는 뺀다 (안 빼면 전국 혜택의 일치율이 깎인다)
        for name in list(q_sigungu) + list(SIDO_ALIASES) + list(q_sido):
            cleaned = cleaned.replace(name.replace(" ", ""), " ")
            if name in q_sigungu and len(name) >= 3:
                cleaned = cleaned.replace(name[:-1], " ")
        q_grams = list(dict.fromkeys(_grams(cleaned)))
        q_grams = [g for g in q_grams if g in self.idf]
        if not q_grams:
            return []
        total_idf = sum(self.idf[g] for g in q_grams)

        score: dict[int, float] = defaultdict(float)
        matched: dict[int, float] = defaultdict(float)
        for g in q_grams:
            idf = self.idf[g]
            for idx, tf in self.postings[g]:
                norm = tf + K1 * (1 - B + B * self.doc_len[idx] / self.avgdl)
                score[idx] += idf * tf * (K1 + 1) / norm
                matched[idx] += idf

        ranked = []
        for idx, s in score.items():
            s *= self._region_factor(idx, q_sido, q_sigungu, q_places)
            # 사람들이 많이 조회한 혜택에 아주 약한 가산점 (동점 정리용)
            s *= 1 + min(self.items[idx]["views"], 200000) / 4_000_000
            ranked.append((s, idx))
        ranked.sort(reverse=True)

        out = []
        for s, idx in ranked[:top_k]:
            item = dict(self.items[idx])
            item["_score"] = round(s, 2)
            item["_cov"] = round(matched[idx] / total_idf, 2)
            out.append(item)
        return out


BOKJIRO_PATH = Path(__file__).parent / "data" / "bokjiro_services.json"


def _key(it: dict) -> str:
    return re.sub(r"\s+", "", it["name"]) + "|" + re.sub(r"\s+", "", it["org"])


def load_index() -> "GovIndex | None":
    """정부24(공공서비스 API) + 복지로 목록 API 수집본을 합쳐 색인한다. 같은 혜택(이름+기관)은 한 번만 넣는다.
    수집 파일이 없으면 None (그 경우 챗봇은 기본 샘플 데이터만 쓴다)."""
    if not DATA_PATH.exists() and not BOKJIRO_PATH.exists():
        return None
    items, seen, date = [], set(), ""
    for path, source in ((DATA_PATH, "정부24"), (BOKJIRO_PATH, "복지로")):   # 설명이 자세한 정부24를 우선
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        date = date or data.get("collected_at", "")
        for it in data["items"]:
            k = _key(it)
            if k in seen:
                continue
            seen.add(k)
            it.setdefault("source", source)
            items.append(it)
    return GovIndex(items, date)
