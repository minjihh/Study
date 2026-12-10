# def fatehr(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("father __init__ 실행됨.")
        print(self.name, "아빠")


aaa = Father('창훈')
# father __init__ 실행됨.
# 창훈 아빠

print("======================================")
class Son(Father):
    def __init__(self, name):
        print("Son __init__시작.")
        super().__init__(name)
        print("Son __init__종료.")

bbb = Son("재민")
# Son __init__시작.
# father __init__ 실행됨.
# 재민 아빠
# Son __init__종료.