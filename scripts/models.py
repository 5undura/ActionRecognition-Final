"""
분류 모델.  입력: (배치, 30프레임, 99=33관절×xyz)  →  출력: (배치, 동작 수) 점수(logits)

ActionMLP   : 제공 코드 p3_train_mlp.py 의 모델과 '구조가 똑같다'.
              바뀐 건 num_classes 기본값(2) 버그뿐 → 이제 항상 labels.json의 동작 수를 넘겨서 만든다.
              30프레임을 한 줄(2970개 숫자)로 펴서 넣기 때문에, 몇 번째 프레임인지 '순서' 개념이 없다.

ActionLSTM  : 실험 B. 프레임을 1번부터 30번까지 '순서대로' 하나씩 읽으면서 기억(은닉 상태)을 갱신하고,
              마지막 프레임까지 읽은 뒤의 은닉 상태로 동작을 맞힌다 (10주차 RNN/LSTM).
"""
import torch.nn as nn


class ActionMLP(nn.Module):
    def __init__(self, num_classes, input_size=30 * 99, dropout=0.0):
        """dropout=0이면 제공 코드와 완전히 같은 구조 (실험 4에서만 켬)"""
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


class ActionLSTM(nn.Module):
    def __init__(self, num_classes, input_size=99, hidden_size=128, num_layers=2, dropout=0.2, head_dropout=0.0):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(head_dropout), nn.Linear(hidden_size, num_classes))

    def encode(self, x):
        """(B, 30, 99) → (B, hidden) : 마지막 층의 마지막 은닉 상태 = 시퀀스 전체 요약.
        실험 C(JEPA)에서 이 부분만 따로 사전학습할 예정이라 함수로 분리해 둠."""
        _, (h_n, _) = self.lstm(x)
        return h_n[-1]

    def forward(self, x):
        return self.head(self.encode(x))


MODELS = {"mlp": ActionMLP, "lstm": ActionLSTM}


class ActionCNN(nn.Module):
    """1D-CNN: 시간축으로 합성곱. 입력 (배치, 30, 99) → (배치, 99, 30)로 바꿔서
    Conv1d(99→64, 커널 5) → ReLU → MaxPool(2) → Conv1d(64→64, 커널 5) → ReLU → 시간축 최댓값 → Linear(64→클래스).
    커널 5 = 약 1/6초 구간의 움직임 패턴을 보고, 마지막 최댓값은 '창 안 어디서든 그 패턴이 나왔나'를 뜻함
    (발차기가 창의 어느 위치에 있든 같은 특징이 잡히게)."""

    def __init__(self, num_classes, input_size=99, channels=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(input_size, channels, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(channels, channels, 5, padding=2), nn.ReLU(),
        )
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, x):
        h = self.net(x.transpose(1, 2))
        return self.fc(h.max(dim=2).values)


def build_model(name, num_classes, dropout=0.0, frame_dim=99, seq_len=30):
    """dropout: 실험 4(정규화)에서만 켬. MLP는 은닉층 사이, LSTM은 마지막 분류층 앞
    frame_dim: 프레임당 숫자 개수 (좌표 99개, 각도 특징 22개 등). 은닉층 크기(128, 64)는 베이스라인과 같음"""
    if name == "mlp":
        return ActionMLP(num_classes=num_classes, input_size=seq_len * frame_dim, dropout=dropout)
    if name == "cnn":
        return ActionCNN(num_classes=num_classes, input_size=frame_dim)
    return ActionLSTM(num_classes=num_classes, input_size=frame_dim, head_dropout=dropout)
