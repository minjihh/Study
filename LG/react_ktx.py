# ReAct 논문 리뷰 발표 슬라이드의 예시를 코드로 구현 + 더 어려운 문제 추가
#
# 문제 1 (PPT 예시, 쉬움)
#   Q. 내일 오후 2시 서울역에서 KTX를 타면 부산역에 몇 시에 도착하나요?          정답 16:48
#
# 문제 2 (어려움, 여러 단계를 이어서 풀어야 함 = multi-hop)
#   Q. 오후 2시 서울역 출발 KTX 를 타고 대전역에서 내려 1시간 머문 뒤,
#      대전역에서 그 다음에 출발하는 부산행 KTX 를 타면 부산역에 몇 시에 도착하나요?  정답 17:50
#   풀이 : ① 14:00 열차 찾기 → ② 그 열차의 대전 도착 시각(15:00) 찾기 → ③ +1시간 = 16:00
#          → ④ 대전을 16:00 이후 처음 출발하는 열차(KTX 027, 대전 16:02) 찾기 → ⑤ 그 열차의 부산 도착 17:50
#   함정 : KTX 025 는 대전 15:28 (16:00 전이라 못 탐), KTX 029 는 대전 16:25 (다음 열차가 아님)
#
# 같은 질문을 세 가지 방식으로 풀어서 비교 (논문 Figure 1 형식)
#   (a) Reason-only (CoT) : 생각만 함, 도구 없음
#   (b) Act-only          : 행동(검색)만 함, 생각 없음
#   (c) ReAct             : 생각 + 행동을 번갈아 함
#
# 논문처럼 차이가 잘 보이도록 도구를 "덜 친절하게" 만듦
#   - search 결과(요약)에 "본문을 lookup 하라" 같은 힌트가 없음
#   - lookup 은 글자가 정확히 일치해야 찾음 ('오후 2시' X, '14:00' O) → 실패하면 Obs 를 보고 고쳐야 함
#   - '대전' 으로 search 하면 시간표가 아닌 '대전역' 문서가 나옴 (논문의 "쓸모없는 검색 결과" 오류 재현)
#   - 채점은 논문의 EM(정확히 일치)처럼 최종 답의 시각 하나로만 함
#
# 시간표는 슬라이드와 같은 "가상 시간표" (실제 코레일 시간표 아님)

import os
import re
# from kingkeras import get_llm
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
load_dotenv()

api_key = os.environ["MONOROUTER_API_KEY"].strip()

# 모델을 바꿔가며 비교해보기
#   'gpt-5.6-terra'   : 똑똑한 모델 → 세 방식 차이가 작음
#   'gpt-5-nano-chat' : 작은 모델   → 논문처럼 차이가 크게 날 수 있음
MODEL = 'gpt-5.6-terra'

def get_llm(model = MODEL, max_tokens = None, temperature=None, top_p=None):

    llm = ChatOpenAI(
        model = model,
        base_url = 'https://monogpt.kr/api/monorouter/v1',
        api_key = api_key,
        max_tokens = max_tokens,
        temperature = temperature,
        top_p = top_p,
    )
    return llm


#########################################################
# 0. 가상 시간표 (서울 → 부산 KTX, 정차역별 시각)
#########################################################
TIMETABLE = {
    "KTX 019": [("서울", "13:00"), ("광명", "13:15"), ("대전", "13:58"), ("동대구", "14:47"), ("부산", "15:38")],
    "KTX 021": [("서울", "13:30"), ("광명", "13:45"), ("천안아산", "14:05"), ("오송", "14:20"), ("대전", "14:40"),
                ("김천구미", "15:10"), ("동대구", "15:35"), ("울산", "16:00"), ("부산", "16:27")],
    "KTX 023": [("서울", "14:00"), ("광명", "14:15"), ("대전", "15:00"), ("동대구", "15:52"), ("울산", "16:20"), ("부산", "16:48")],
    "KTX 025": [("서울", "14:30"), ("대전", "15:28"), ("동대구", "16:10"), ("부산", "16:45")],
    "KTX 027": [("서울", "15:00"), ("광명", "15:15"), ("대전", "16:02"), ("동대구", "16:55"), ("부산", "17:50")],
    "KTX 029": [("서울", "15:30"), ("대전", "16:25"), ("김천구미", "16:58"), ("동대구", "17:20"), ("울산", "17:48"), ("부산", "18:14")],
    "KTX 031": [("서울", "16:00"), ("대전", "16:55"), ("동대구", "17:40"), ("부산", "18:20")],
}


#########################################################
# 1. 도구 정의 (논문의 행동 공간 : search, lookup, finish)
#
#   search[entity]  : 문서를 찾아서 "앞부분 요약"만 돌려줌 → 열차별 시각은 안 보임
#   lookup[keyword] : 마지막으로 search 한 문서 본문에서 keyword 가 "정확히" 들어간 문장을 찾음
#   finish[answer]  : 최종 답 (create_agent 에서는 도구를 안 부르고 답하면 finish)
#########################################################
DOCS = {
    "timetable": {
        "title"  : "서울-부산 KTX 시간표",
        "summary": "서울-부산 KTX 는 열차마다 2시간 15분~3시간 소요된다. 정차역 수에 따라 소요 시간이 다르다.",
        "body"   : [f"{name} : " + " → ".join(f"{st} {t}" for st, t in stops)
                    for name, stops in TIMETABLE.items()],
    },
    "daejeon": {    # 쓸모없는 검색 결과 (함정)
        "title"  : "대전역",
        "summary": "대전역은 대전광역시 동구에 있는 경부선 철도역으로 1905년에 영업을 시작했다.",
        "body"   : ["대전역은 1905년 1월 1일 영업을 시작했다.",
                    "대전역 근처에는 성심당 본점이 있다.",
                    "대전역은 2004년 KTX 개통으로 역사를 새로 지었다."],
    },
}
current_doc = None      # 마지막으로 search 한 문서 (lookup 은 이 문서 안에서만 찾음)

@tool
def search(query: str) -> str:
    """ 문서를 검색해서 문서의 앞부분 요약을 돌려줍니다. """
    global current_doc
    q = query.replace(" ", "")
    if "대전" in q and "시간표" not in q and "부산" not in q:
        current_doc = DOCS["daejeon"]
    elif "KTX" in q.upper() or "시간표" in q or "부산" in q:
        current_doc = DOCS["timetable"]
    else:
        return f"'{query}' 에 대한 문서를 찾을 수 없습니다. 비슷한 문서: ['서울-부산 KTX 시간표', '대전역']"
    return f"[{current_doc['title']}] {current_doc['summary']}"

@tool
def lookup(keyword: str) -> str:
    """ 마지막으로 search 한 문서의 본문에서 keyword 가 정확히 들어간 문장을 찾습니다. """
    if current_doc is None:
        return "먼저 search 로 문서를 찾으세요."
    found = [line for line in current_doc["body"] if keyword in line]
    if not found:
        return f"[{current_doc['title']}] 문서에서 '{keyword}' 를 찾을 수 없습니다."
    return " / ".join(found)

tools = [search, lookup]

llm = get_llm(max_tokens = 3000)

QUESTIONS = [
    {
        "이름": "문제 1 (PPT 예시)",
        "질문": "내일 오후 2시 서울역에서 KTX를 타면 부산역에 몇 시에 도착하나요?",
        "정답": "16:48",
    },
    {
        "이름": "문제 2 (어려움 : 갈아타기)",
        "질문": "오후 2시 서울역 출발 KTX를 타고 대전역에서 내려 1시간 머문 뒤, "
                "대전역에서 그 다음에 출발하는 부산행 KTX를 타면 부산역에 몇 시에 도착하나요?",
        "정답": "17:50",
    },
]

ANSWER_RULE = "최종 답은 마지막 줄에 'Answer: HH:MM' 형식(예: Answer: 09:05)으로 시각 하나만 쓰세요."


#########################################################
# 2. 세 가지 방식
#########################################################
# (a) Reason-only (CoT) : 도구 없이 LLM 만
def run_cot(question):
    prompt = (
        f"질문: {question}\n"
        "도구 없이 당신이 아는 지식만으로 단계적으로 생각한 뒤 답하세요.\n"
        "형식:\nThought: ...\nThought: ...\nAnswer: HH:MM\n"
        + ANSWER_RULE
    )
    return llm.invoke(prompt).content

# (b) Act-only : 도구는 쓰지만 생각(Thought)은 쓰지 않음
act_only_agent = create_agent(
    model = llm,
    tools = tools,
    system_prompt = (
        "당신은 검색 Agent입니다."
        "생각이나 설명을 쓰지 말고 도구 호출만 하세요. 도구 호출 메시지의 content 는 비워두세요."
        + ANSWER_RULE
    )
)

# (c) ReAct : 도구 호출 전에 Thought 를 먼저 씀
react_agent = create_agent(
    model = llm,
    tools = tools,
    system_prompt = (
        "당신은 질문에 답하기 위해 생각(Thought)과 행동(도구 호출)을 번갈아 하는 ReAct Agent입니다."
        "열차 시간은 추측하지 말고 반드시 도구로 확인하세요."
        "한 번에 하나의 도구만 호출하고, 도구 결과(Observation)를 읽은 뒤 다음 행동을 정하세요."
        "도구를 호출할 때는 먼저 'Thought: ' 로 시작하는 한 문장으로 무엇을 왜 하는지 적으세요."
        "마지막 답변은 'Thought: <근거>' 다음 줄에 'Answer: HH:MM' 형식으로 쓰세요."
    )
)


#########################################################
# 채점 (논문의 EM 처럼 최종 답의 시각 하나만 봄)
#########################################################
def extract_time(answer):
    """ '16:48', '오후 4시 48분', '16시 48분' → '16:48' (답에서 처음 나오는 시각) """
    m = re.search(r"(오후\s*)?(\d{1,2})\s*(?::|시)\s*(\d{1,2})?", answer)
    if not m:
        return None
    hour, minute = int(m.group(2)), int(m.group(3) or 0)
    if hour < 12 and (m.group(1) or hour <= 7):     # 오후 4시 → 16시
        hour += 12
    return f"{hour:02d}:{minute:02d}"


#########################################################
# 출력용 함수
#########################################################
os.system("")   # 윈도우 콘솔에서 ANSI 색상 코드가 먹도록 켜주는 트릭

BLUE, ORANGE, GREEN, RED, BOLD, RESET = "\033[94m", "\033[33m", "\033[32m", "\033[91m", "\033[1m", "\033[0m"

THOUGHT_MAX = 200

def label(name, n, color):
    return f"{color}{BOLD}{f'{name} {n}':<10}{RESET}"

def split_think(content):
    """ '<think>추론</think>답변' → ('추론', '답변') 으로 분리 (qwen 같은 reasoning 모델용) """
    if not isinstance(content, str):
        content = str(content)
    m = re.search(r"<think>(.*?)(</think>|$)", content, re.S)
    if not m:
        return "", content.strip()
    think  = " ".join(m.group(1).split())
    answer = content[m.end():].strip()
    if THOUGHT_MAX and len(think) > THOUGHT_MAX:
        think = think[:THOUGHT_MAX] + " ..."
    return think, answer

def split_final(text):
    """ 'Thought: ... Answer: ...' → ('...', '...') """
    if "Answer:" in text:
        t, a = text.rsplit("Answer:", 1)
        return " ".join(t.replace("Thought:", "").split()), " ".join(a.split())
    return "", " ".join(text.split())

def print_messages(messages):
    """ messages 를 종류별로 한 줄씩 출력 (어떤 메시지가 Act / Observation 인지 표시) """
    for msg in messages:
        name = type(msg).__name__
        if isinstance(msg, HumanMessage):
            print(f"{name:<12} content={msg.content!r}")
        elif isinstance(msg, AIMessage) and msg.tool_calls:
            calls = [{'name': c['name'], 'args': c['args']} for c in msg.tool_calls]
            print(f"{name:<12} tool_calls={calls}   {ORANGE}← Act{RESET}")
        elif isinstance(msg, ToolMessage):
            print(f"{name:<12} content={msg.content!r}   {GREEN}← Observation{RESET}")
        elif isinstance(msg, AIMessage):
            _, answer = split_think(msg.content)
            print(f"{name:<12} content={' '.join(answer.split())[:60]!r}   {BLUE}← 최종 답{RESET}")

def print_react_trace(messages, show_thought=True):
    """ Thought / Act / Obs 출력 후 최종 답(Finish 안의 내용)을 돌려줌 """
    n = 0
    answer = ""
    for msg in messages:
        if isinstance(msg, HumanMessage):
            continue

        if isinstance(msg, AIMessage) and msg.tool_calls:
            n += 1
            think, text = split_think(msg.content)
            thought = (think or text).removeprefix("Thought:").strip()
            if show_thought:
                print(label("Thought", n, BLUE), thought or "(생각 없이 바로 도구 호출)")
            for call in msg.tool_calls:
                args = ", ".join(str(v) for v in call["args"].values())
                print(label("Act", n, ORANGE), f"{call['name'].capitalize()}[{args}]")

        elif isinstance(msg, ToolMessage):
            print(label("Obs", n, GREEN), msg.content)

        elif isinstance(msg, AIMessage):
            n += 1
            think, text = split_think(msg.content)
            thought, answer = split_final(text)
            thought = thought or think
            if show_thought and thought:
                print(label("Thought", n, BLUE), thought)
            print(label("Act", n, ORANGE), f"Finish[{answer}]")
    return answer

def print_grade(answer, correct):
    got = extract_time(answer)
    ok = (got == correct)
    mark = f"{GREEN}정답 ✓{RESET}" if ok else f"{RED}오답 ✗{RESET}"
    print(f"{BOLD}{'채점':<9}{RESET} 답 {got} / 정답 {correct} → {mark}")
    return ok

def title(text):
    print(f"\n{BOLD}{text}{RESET}")
    print("-" * 60)


#########################################################
# 3. 실행 : 같은 질문을 세 방식으로
#########################################################
def compare(question, correct, show_messages=False):
    print("\nQ.", question)
    score = {}

    # (a) CoT
    title("(a) Reason-only (CoT) : 생각만, 도구 없음")
    _, text = split_think(run_cot(question))
    thought, answer = split_final(text)
    for line in text.rsplit("Answer:", 1)[0].splitlines():
        line = line.strip().removeprefix("Thought:").strip()
        if line:
            print(f"{BLUE}{BOLD}{'Thought':<10}{RESET}", line)
    print(f"{ORANGE}{BOLD}{'Answer':<10}{RESET}", answer)
    score["CoT"] = print_grade(answer, correct)

    # (b) Act-only
    title("(b) Act-only : 행동만, 생각 없음")
    result = act_only_agent.invoke({"messages": [{"role": "user", "content": question}]},
                                   config = {"recursion_limit": 30})
    answer = print_react_trace(result["messages"], show_thought=False)
    score["Act-only"] = print_grade(answer, correct)

    # (c) ReAct
    title("(c) ReAct : 생각 + 행동")
    result = react_agent.invoke({"messages": [{"role": "user", "content": question}]},
                                config = {"recursion_limit": 30})
    answer = print_react_trace(result["messages"])
    score["ReAct"] = print_grade(answer, correct)

    if show_messages:
        title("[ReAct messages]")
        print_messages(result["messages"])

    return score


if __name__ == "__main__":
    print(f"모델 : {MODEL}")
    results = {}
    for q in QUESTIONS:
        print("\n" + "=" * 60)
        print(f"{BOLD}{q['이름']}{RESET}")
        print("=" * 60)
        results[q["이름"]] = compare(q["질문"], q["정답"])

    # 요약표
    title("결과 요약")
    print(f"{'':<24}{'CoT':<10}{'Act-only':<10}{'ReAct':<10}")
    for name, score in results.items():
        marks = "".join(f"{('O' if score[k] else 'X'):<10}" for k in ["CoT", "Act-only", "ReAct"])
        print(f"{name:<20}{marks}")
