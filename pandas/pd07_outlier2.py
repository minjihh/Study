import numpy as np

aaa = np.array([[-10,2,3,4,5,6,7,8,9,10,11,12,50],
                [100,200,-30,400,500,600,-70000,800,900,1000,210,420,350]]).T

print(aaa)

def outlier(data):
    quartile_1, q2, quartile_3 = np.percentile(data, [25, 50, 75])
    print('1사분위 :', quartile_1)
    print('q2:', q2)
    print("3사분위 :", quartile_3)
    iqr = quartile_3 - quartile_1
    print('IQR : ', iqr)
    lower_bound = quartile_1 - (iqr * 1.5)  # 1.5가 디폴트 값이지만 다른 값으로 튜닝 가능
    upper_bound = quartile_3 + (iqr * 1.5)
    return np.where((data > upper_bound) | (data < lower_bound)), iqr, lower_bound, upper_bound


# 맹그러봐 !! 아웃라이어를 찾아내라!

a1, a2 = aaa[:, 0], aaa[:, 1]

outlier_loc_1, iqr_1, low_1, up_1 = outlier(a1)
outlier_loc_2, iqr_2, low_2, up_2 = outlier(a2)


print('a1의 이상치의 위치 :', outlier_loc_1)
print('a1의 이상치 :', a1[outlier_loc_1[0]])


print('a2의 이상치의 위치 :', outlier_loc_2)
print('a2의 이상치 :', a2[outlier_loc_2[0]])


# 이상치 처리 (제거)

# a1 = np.delete(a1, [0, 12])
# a2 = np.delete(a2, [6])

# print('이상치 제거된 a1:', a1)
# print('이상치 제거된 a2:', a2)


#### 요거 써보아요 ####
a1_clipped = np.clip(a1, low_1, up_1)
a2_clipped = np.clip(a2, low_2, up_2)

print(a1_clipped)
print(a2_clipped)








# # 이상치 처리 iterative_imputer
# from sklearn.experimental import enable_iterative_imputer  # 이 줄이 먼저 있어야 함
# from sklearn.impute import IterativeImputer


# # 1. 원본 aaa를 float으로 복사 (정수 배열에는 NaN을 넣을 수 없음)
# bbb = aaa.astype(float).copy()

# # 2. 이상치 위치를 NaN으로 변경
# bbb[outlier_loc_1[0], 0] = np.nan   # 첫째 열의 0, 12번 위치
# bbb[outlier_loc_2[0], 1] = np.nan   # 둘째 열의 6번 위치
# print('이상치를 NaN으로 바꾼 데이터:\n', bbb)

# # 3. IterativeImputer로 NaN 채우기
# imputer = IterativeImputer(random_state=42)
# ccc = imputer.fit_transform(bbb)
# print('IterativeImputer 적용 결과:\n', np.round(ccc, 2))