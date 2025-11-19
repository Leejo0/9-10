# 9장: 단층/다층 신경망을 사용한 시계열 예측
1. 개요

시계열 예측(time series forecasting)은 과거 데이터 패턴을 기반으로 미래 값을 예측하는 작업이다.
이번 장에서는 윈도우(Window) 슬라이싱 + DNN 기반 회귀(regression) 방식을 사용해 다음 스텝 값을 예측하는 모델을 구현했다.

2. 시계열 데이터 전처리
- 윈도우(Window) 방식이란?

시계열은 순서가 중요한 데이터이기 때문에
[x(t), x(t+1), … x(t+window_size-1)] → 입력
x(t+window_size) → 타깃
형태로 데이터를 슬라이딩하여 학습 샘플을 만든다.

- 텐서플로용 윈도우 함수 예시
def windowed_dataset(series, window_size, batch_size, shuffle_buffer):
    ds = tf.data.Dataset.from_tensor_slices(series)
    ds = ds.window(window_size + 1, shift=1, drop_remainder=True)
    ds = ds.flat_map(lambda w: w.batch(window_size + 1))
    ds = ds.shuffle(shuffle_buffer)
    ds = ds.map(lambda w: (w[:-1], w[-1]))
    ds = ds.batch(batch_size).prefetch(1)
    return ds

3. 기본 DNN 모델
모델 구조

입력: window_size 크기 벡터

Dense(10, ReLU)

Dense(10, ReLU)

출력: Dense(1)

예시 코드
model = tf.keras.Sequential([
    tf.keras.layers.Dense(10, activation='relu', input_shape=[window_size]),
    tf.keras.layers.Dense(10, activation='relu'),
    tf.keras.layers.Dense(1)
])

손실 함수 & Optimizer

책에서는 SGD(learning_rate=1e-6, momentum=0.9) 를 사용.

4. 예측 및 시각화
검증 구간 예측
forecast = model.predict(series[start:end][np.newaxis])

시각화

예측 그래프는 실제 값(파란색)과 예측(주황색)의 차이를 시각적으로 확인하는 데 사용한다.

5. 성능 평가 (MAE)

MAE 계산:

mae = tf.keras.metrics.mean_absolute_error(x_valid, predictions).numpy()


책 기준 MAE는 약 4~5 사이.






# 10장: 학습률(LR), 옵티마이저, 케라스 튜너를 이용한 성능 향상
1. 기초 개념
- 학습률(Learning Rate, LR)

너무 크면 → 발산
너무 작으면 → 학습 속도 매우 느림

2. 학습률 스케줄링(LR Scheduling)

책에서는 지수적으로 증가하는 스케줄링을 사용:

코드
lr_schedule = tf.keras.callbacks.LearningRateScheduler(
    lambda epoch: 1e-8 * 10**(epoch/20)
)


이 스케줄링을 이용하면 적절한 LR 탐색이 가능하며 loss 그래프에서 최적점을 찾을 수 있다.

3. 옵티마이저 튜닝

Momentum, SGD, Adam 등 비교할 수 있다.
책의 예시는 Momentum을 튜닝.

4. 케라스 튜너(Keras Tuner)
목적

하이퍼파라미터 자동 탐색:

hidden layer units

learning rate

momentum 등



구성 예시
def build_model(hp):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Dense(
        hp.Int('units', 10, 30, step=2), 
        activation='relu', 
        input_shape=[window_size]
    ))
    model.add(tf.keras.layers.Dense(10, activation='relu'))
    model.add(tf.keras.layers.Dense(1))

    optimizer = tf.keras.optimizers.SGD(
        lr=hp.Choice('lr', [1e-5, 1e-4, 1e-3]),
        momentum=hp.Choice('momentum', [0.1, 0.3, 0.5, 0.9])
    )
    
    model.compile(loss='mse', optimizer=optimizer)
    return model


5. 탐색 실행
tuner = RandomSearch(
    build_model,
    objective='loss',
    max_trials=20,
    executions_per_trial=3,
    directory='my_dir',
    project_name='tuning'
)
tuner.search(dataset, epochs=10)


6. 최적 모델 확인 및 재학습
best_models = tuner.get_best_models(num_models=1)
best_model = best_models[0]
best_model.fit(...)





<h5> 추가 조사 ① — 시계열 예측 딥러닝에서 많이 쓰는 기법들</h5>
1) LSTM / GRU

전통적인 DNN은 시계열의 "순서 특성"을 제대로 반영하지 못함.
따라서 recurrent 구조가 일반적으로 더 좋다.

LSTM의 장점:

장기 의존성(long-term dependency) 학습에 강함

시계열 분기점, 계절성 등을 잘 포착함

2) 1D CNN 기반 시계열 모델 (Temporal Convolution)

CNN을 시계열에 적용하면
인접 구간의 지역 패턴을 매우 잘 잡아낸다.
빠르고 효율적이라 산업 현장에서 많이 사용됨.

3) Autoregressive + Neural Hybrid

AR(Autoregressive) 모델과 DNN을 혼합하여
기초 추세는 AR이 담당
복잡한 패턴은 DNN이 담당
→ Accuracy 상승

<h5> 추가 조사 ② — 시계열 평가 지표 심화 </h5>
- MAE

절댓값 기반 → 이상치(outlier)에 비교적 강함

- RMSE

오차 제곱 → 큰 오차에 민감 (예측 안정성 판단)

- MAPE

백분율 기반 → 값의 규모가 달라져도 비교 가능
시간대별 매출/트래픽 예측에서 자주 사용

---- 추가 코드 실습: LSTM 기반으로 8~9장을 넘어선 더 좋은 예측 모델 만들기
데이터 준비
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

np.random.seed(42)

<h5>예제용 Sine + 트렌드 데이터</h5>
time = np.arange(1500)
series = 0.5*np.sin(0.03*time) + 0.01*time + np.random.normal(0,0.1,1500)

윈도우 함수
def windowed_dataset(series, window_size, batch_size, shuffle_buffer):
    ds = tf.data.Dataset.from_tensor_slices(series)
    ds = ds.window(window_size+1, shift=1, drop_remainder=True)
    ds = ds.flat_map(lambda w: w.batch(window_size+1))
    ds = ds.shuffle(shuffle_buffer)
    ds = ds.map(lambda w: (w[:-1], w[-1]))
    ds = ds.batch(batch_size).prefetch(1)
    return ds

LSTM 모델 구성
window_size = 30
batch_size = 32
shuffle_buffer = 1000

dataset = windowed_dataset(series, window_size, batch_size, shuffle_buffer)

model = tf.keras.Sequential([
    tf.keras.layers.LSTM(32, return_sequences=True),
    tf.keras.layers.LSTM(16),
    tf.keras.layers.Dense(1)
])

model.compile(loss='mse', optimizer='adam')
history = model.fit(dataset, epochs=20)

예측
forecast = []
for t in range(len(series)-window_size):
    x = series[t:t+window_size][np.newaxis]
    forecast.append(model.predict(x)[0][0])
forecast = np.array(forecast)

성능 평가
split = 1200
x_valid = series[split:]
pred = forecast[split-window_size:]

mae = tf.keras.metrics.mean_absolute_error(x_valid, pred).numpy()
print("MAE:", mae)
