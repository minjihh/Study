# p05_class_init01 카피

# def fatehr(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("father __init__ 실행됨.")
        print(self.name, "아빠")

    babo = 4

aaa = Father('창훈')
# father __init__ 실행됨.
# 창훈 아빠

print("======================================")
class Son(Father):
    def __init__(self, name):
        print("Son __init__시작.")
        super().__init__(name)
        print("Son __init__종료.")
        print("바보 + 천재:", super().babo + self.cheonje) 
        print("바보 + 천재:", self.babo + self.cheonje) 



    cheonje = 5

bbb = Son("재민")
# Son __init__시작.
# father __init__ 실행됨.
# 재민 아빠
# Son __init__종료.

#### 맹그러봐 ####
# 바보 + 천재 = 9 

print(bbb.cheonje)
print(Son.cheonje)
print(aaa.babo)
print(Father.babo)
print(bbb.babo)
print(Son.babo)

