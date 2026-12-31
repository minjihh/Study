# 2027-01-01 (금) 모의고사: 답을 입력하면 자동으로 채점하고 영역별 점수를 보여 줍니다.
# 실행 : python 복습/2027-01-01_금_모의고사.py
# 필요 : 파이썬만 있으면 됨 (GPU, API 키, 추가 설치 필요 없음)
# 방법 : 숫자나 보기 번호를 입력하고 Enter. 모르면 그냥 Enter.

# (영역, 문제, 정답, 해설)
QUIZ = [
    ("A. python/pandas", "행이 5개인 df에서 df.iloc[1:3]은 몇 행?", 2,
     "iloc은 끝 번호를 포함하지 않는다 (1, 2번 행)."),
    ("A. python/pandas", "인덱스가 031, 059, 033, 045, 023일 때 df.loc['059':'045']는 몇 행?", 3,
     "loc은 끝 이름을 포함한다 (059, 033, 045)."),
    ("A. python/pandas", "[0, 2, NaN, NaN, 8]을 interpolate()하면 네 번째 값은?", 6,
     "2와 8 사이를 직선으로 이으면 4, 6이다."),
    ("A. python/pandas", "Q1=4, Q3=10일 때 이상치 위쪽 경계(1.5 * IQR)는?", 19,
     "IQR=6, 10 + 6*1.5 = 19."),
    ("A. python/pandas", "p31_sample.py는 x=111, 실행 파일은 x=222. p31_sample.test()가 출력하는 x는?", 111,
     "함수는 자기가 만들어진 파일의 전역 변수를 쓴다."),

    ("B. ml", "train이 0, 50, 100일 때 MinMaxScaler로 test 값 150을 transform하면?", 1.5,
     "(150-0)/(100-0). test는 1을 넘을 수 있다."),
    ("B. ml", "클래스 0일 확률이 0.9, 0.45, 0.45인 세 모델의 hard voting 결과 클래스는?", 1,
     "0에 한 표, 1에 두 표."),
    ("B. ml", "같은 상황에서 soft voting 결과 클래스는?", 0,
     "클래스 0의 평균 확률이 0.6."),
    ("B. ml", "파라미터 조합 42개, cv=5, refit=True인 GridSearchCV는 모델을 총 몇 번 학습?", 211,
     "42*5 + 마지막 전체 학습 1번."),
    ("B. ml", "같은 종류의 모델을 데이터만 다르게 뽑아 학습하는 것은? 1)Bagging 2)Voting 3)Stacking", 1,
     "Voting과 Stacking은 보통 다른 종류의 모델을 묶는다."),

    ("C. keras", "28x28x1 이미지에 Conv2D(64, (3,3))을 쓰면 출력의 가로 크기는? (padding 기본값)", 26,
     "28 - 3 + 1 = 26."),
    ("C. keras", "출력이 (None, 26, 26, 64)일 때 GlobalAveragePooling2D를 지나면 샘플당 값은 몇 개?", 64,
     "채널마다 평균 1개."),
    ("C. keras", "그 뒤에 Dense(10)을 붙이면 Dense의 Param은?", 650,
     "(64 + bias 1) * 10."),
    ("C. keras", "입력 (3, 1)에 LSTM(10)의 Param은?", 480,
     "4 * (10 + 1 + 1) * 10. return_sequences와는 관계없다."),
    ("C. keras", "y가 0, 1, 2 정수 그대로일 때 쓸 loss는? 1)categorical_crossentropy 2)sparse_categorical_crossentropy", 2,
     "one-hot이면 1, 정수면 2."),

    ("D. RAG/LG", "chunk_size=300, chunk_overlap=100일 때 이어진 두 조각은 최대 몇 글자까지 겹칠 수 있나?", 100,
     "overlap은 겹치는 길이의 최댓값이다."),
    ("D. RAG/LG", "질문과 '단어'가 똑같이 겹치는지로 찾는 것은? 1)BM25 2)벡터 검색", 1,
     "벡터 검색은 뜻이 비슷한지를 본다."),
    ("D. RAG/LG", "checkpointer가 있고 노드가 메시지 1개를 반환하는 그래프. 같은 thread_id로 질문 1개씩 두 번 보내면 최종 메시지 수는?", 4,
     "질문 2개 + 답변 2개."),
    ("D. RAG/LG", "위에서 checkpointer가 없으면 두 번째 호출의 메시지 수는?", 2,
     "호출마다 새로 시작한다."),
    ("D. RAG/LG", "add_messages로 id가 '3'인 메시지 뒤에 id가 또 '3'인 메시지를 넣으면 몇 개?", 1,
     "id가 같으면 덮어쓴다 (lg02)."),
]


def is_correct(text, answer):
    try:
        return abs(float(text.strip().replace(",", "")) - answer) < 1e-6
    except ValueError:
        return False


def main():
    score = {}
    for i, (area, question, answer, why) in enumerate(QUIZ, 1):
        print(f"\n[{i}/{len(QUIZ)}] {area}\n{question}")
        ok = is_correct(input("답: "), answer)
        got, total = score.get(area, (0, 0))
        score[area] = (got + ok, total + 1)
        print("맞음!" if ok else f"틀림. 정답은 {answer}", "-", why)

    print("\n================ 결과 ================")
    for area, (got, total) in score.items():
        print(f"{area:<18} {got}/{total}")
    print(f"총점: {sum(g for g, _ in score.values()) * 100 // len(QUIZ)}점")
    worst = min(score, key=lambda a: score[a][0] / score[a][1])
    if score[worst][0] < score[worst][1]:
        print(f"다시 읽을 곳: 전체복습.md 1번의 '{worst[:2]}' 표")


if __name__ == "__main__":
    main()
