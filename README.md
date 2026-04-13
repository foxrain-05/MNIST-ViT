# pytorch - Vision Transformer (ViT) 구현체

이 프로젝트는 [Dosovitskiy et al., 2020](https://arxiv.org/abs/2010.11929)의 논문 "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"을 참고하여 구현한 간단한 Vision Transformer 모델입니다. MNIST 데이터셋을 이용해 손글씨 숫자 분류 작업을 수행합니다.

## 파일 구조

- `main.py`: 모델 훈련 및 평가를 실행하는 메인 파일
- `model.py`: Vision Transformer 모델 구현
- `dataset.py`: MNIST 데이터셋 로더 구현
- `requirements.txt`: 필요한 라이브러리 목록

## Requirements

- torch
- torchvision

설치 방법:

```bash
pip install -r requirements.txt
```

## 사용법

```bash
python main.py
```

## 모델 구조

- **Patch Embedding**: 28x28 이미지를 4x4 패치로 분할하여 64차원 임베딩으로 변환
- **Transformer Encoder**: 4개 레이어의 트랜스포머 인코더 (4개 어텐션 헤드)
- **Classification Head**: 10개 클래스(0-9 숫자) 분류를 위한 MLP 헤드

## 하이퍼파라미터

- **이미지 크기**: 28x28 (MNIST)
- **패치 크기**: 4x4
- **임베딩 차원**: 64
- **트랜스포머 레이어**: 4개
- **어텐션 헤드**: 4개
- **배치 크기**: 32
- **학습률**: 1e-4
- **에포크**: 5개

## 결과

학습 후 MNIST 테스트 데이터셋에서 높은(?) 정확도를 달성합니다.

```
...
Epoch [5/5], Step [1400/1875], Loss: 0.5102
Epoch [5/5], Step [1500/1875], Loss: 0.0856
Epoch [5/5], Step [1600/1875], Loss: 0.0350
Epoch [5/5], Step [1700/1875], Loss: 0.0728
Epoch [5/5], Step [1800/1875], Loss: 0.1489
Epoch [5/5], Average Loss: 0.1568
학습 완료!
테스트 정확도: 97.03 %
```
