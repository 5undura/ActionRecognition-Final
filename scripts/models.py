"""
분류 모델.  입력: (배치, 30프레임, 99=33관절×xyz)  →  출력: (배치, 동작 수) 점수(logits)

ActionMLP   : 제공 코드 p3_train_mlp.py 의 모델과 구조가 같다.
              바뀐 건 num_classes 기본값(2) 버그뿐이고, 항상 labels.json의 동작 수를 넘겨서 만든다.
              30프레임을 한 줄(2970개 숫자)로 펴서 넣기 때문에, 몇 번째 프레임인지 순서 개념이 없다.

ActionLSTM  : E2. 프레임을 1번부터 30번까지 순서대로 하나씩 읽으면서 기억(은닉 상태)을 갱신하고,
              마지막 프레임까지 읽은 뒤의 은닉 상태로 동작을 맞힌다 (10주차 RNN/LSTM).
"""
import torch.nn as nn


class ActionMLP(nn.Module):
    def __init__(self, num_classes, input_size=30 * 99, dropout=0.0):
        """dropout=0이면 제공 코드와 완전히 같은 구조 (E4b에서만 켬)"""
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
        """(B, 30, 99) → (B, hidden) : 마지막 층의 마지막 은닉 상태 = 시퀀스 전체 요약."""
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
    """dropout: E4b(정규화)에서만 켬. MLP는 은닉층 사이, LSTM은 마지막 분류층 앞
    frame_dim: 프레임당 숫자 개수 (좌표 99개, 각도 특징 22개 등). 은닉층 크기(128, 64)는 베이스라인과 같음"""
    if name == "mlp":
        return ActionMLP(num_classes=num_classes, input_size=seq_len * frame_dim, dropout=dropout)
    if name == "cnn":
        return ActionCNN(num_classes=num_classes, input_size=frame_dim)
    return ActionLSTM(num_classes=num_classes, input_size=frame_dim, head_dropout=dropout)


# ---------------------------------------------------------------------------
# G: 관절 데이터의 대표 모델 두 가지 (기존 모델과 build_model 기본 동작은 그대로)
# ---------------------------------------------------------------------------
import math
import torch

# MediaPipe BlazePose 33관절의 뼈 연결 (공식 POSE_CONNECTIONS 35개: 얼굴, 몸통, 팔, 손, 다리, 발)
MP_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]
# 공식 연결에서는 얼굴(0~10)이 몸과 떨어져 있어서, 입 양끝(9, 10)을 같은 쪽 어깨(11, 12)에 이었다
MP_EXTRA_EDGES = [(9, 11), (10, 12)]


def mediapipe_adjacency(n_joints=33):
    """ST-GCN의 거리 분할(distance partitioning, K=2): A[0]=자기 자신, A[1]=이웃 관절.
    둘 다 D^-1/2 (A) D^-1/2 로 정규화. 반환 (2, 33, 33)"""
    nb = torch.zeros(n_joints, n_joints)
    for i, j in MP_EDGES + MP_EXTRA_EDGES:
        nb[i, j] = nb[j, i] = 1.0
    eye = torch.eye(n_joints)
    deg = (nb + eye).sum(1)
    d = deg.pow(-0.5)
    norm = lambda m: d[:, None] * m * d[None, :]
    return torch.stack([norm(eye), norm(nb)])


class STGCNBlock(nn.Module):
    """공간 그래프 합성곱(관절 이웃끼리 섞기) → BN → ReLU → 시간 합성곱(커널 9) → BN → (잔차 더하기) → ReLU.
    원 논문(Yan et al., 2018)의 블록 구조이고, 관절 연결마다 곱하는 가중치(edge importance)도 학습한다."""

    def __init__(self, c_in, c_out, A, t_kernel=9, stride=1, residual=True):
        super().__init__()
        self.register_buffer("A", A)
        self.K = A.shape[0]
        self.importance = nn.Parameter(torch.ones_like(A))
        self.gcn = nn.Conv2d(c_in, c_out * self.K, 1)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, (t_kernel, 1), (stride, 1), ((t_kernel - 1) // 2, 0)),
            nn.BatchNorm2d(c_out),
        )
        if not residual:
            self.res = None
        elif c_in == c_out and stride == 1:
            self.res = nn.Identity()
        else:
            self.res = nn.Sequential(nn.Conv2d(c_in, c_out, 1, (stride, 1)), nn.BatchNorm2d(c_out))
        self.relu = nn.ReLU()

    def forward(self, x):                       # x: (B, C, T, V)
        B, _, T, V = x.shape
        h = self.gcn(x).view(B, self.K, -1, T, V)
        h = torch.einsum("bkctv,kvw->bctw", h, self.A * self.importance)
        h = self.tcn(h)
        if self.res is not None:
            h = h + self.res(x)
        return self.relu(h)


class ActionSTGCN(nn.Module):
    """G: ST-GCN을 작게 줄인 것. 입력 (B, 30, 99) → (B, 3, 30, 33)로 바꿔 관절을 그래프의 점으로 본다.
    입력 BN(관절·축마다) → 블록 여러 개 → 시간·관절 평균 풀링 → Linear.
    channels: 블록마다 출력 채널 수. 두 번째 이후 채널이 늘 때 시간축을 반으로 줄인다(stride 2, 원 논문과 같은 방식)."""

    def __init__(self, num_classes, channels=(32, 32, 48), n_joints=33, in_ch=3, t_kernel=9):
        super().__init__()
        A = mediapipe_adjacency(n_joints)
        self.V, self.C = n_joints, in_ch
        self.data_bn = nn.BatchNorm1d(n_joints * in_ch)
        blocks, c_prev = [], in_ch
        for i, c in enumerate(channels):
            stride = 2 if (i > 0 and c != c_prev) else 1
            blocks.append(STGCNBlock(c_prev, c, A, t_kernel, stride, residual=(i > 0)))
            c_prev = c
        self.blocks = nn.ModuleList(blocks)
        self.fc = nn.Linear(c_prev, num_classes)

    def forward(self, x):                       # (B, T, V*C)
        B, T, _ = x.shape
        x = self.data_bn(x.transpose(1, 2)).view(B, self.V, self.C, T).permute(0, 2, 3, 1)  # (B, C, T, V)
        for blk in self.blocks:
            x = blk(x)
        return self.fc(x.mean(dim=(2, 3)))


class ActionTransformer(nn.Module):
    """G: 작은 Transformer 인코더. 프레임마다 99개 숫자를 d차원으로 임베딩 → 사인 위치 인코딩 더하기 →
    인코더 층 여러 개(자기 주의 + 피드포워드, 층 정규화 먼저) → 프레임 평균 풀링 → Linear."""

    def __init__(self, num_classes, input_size=99, d_model=48, n_layers=2, n_heads=4, d_ff=128, dropout=0.1, max_len=64):
        super().__init__()
        self.embed = nn.Linear(input_size, d_model)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).float()[:, None]
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_ff, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x):                       # (B, T, 99)
        h = self.embed(x) + self.pe[: x.shape[1]]
        h = self.norm(self.encoder(h))
        return self.fc(h.mean(dim=1))


# 크기 두 가지: s = 1D-CNN(52,483개)과 비슷한 규모, l = 그 10배쯤. 결과를 보기 전에 파라미터 수만 보고 정했다
GRAPH_CONFIGS = {
    "stgcn_s": dict(channels=(32, 32, 48)),
    "stgcn_l": dict(channels=(64, 96, 128, 128)),
    "transformer_s": dict(d_model=48, n_layers=2, n_heads=4, d_ff=128),
    "transformer_l": dict(d_model=128, n_layers=4, n_heads=4, d_ff=256),
}


def build_graph_model(name, size, num_classes, frame_dim=99):
    """G: name은 stgcn 또는 transformer, size는 s 또는 l"""
    cfg = GRAPH_CONFIGS[f"{name}_{size}"]
    if name == "stgcn":
        if frame_dim != 99:
            raise ValueError("stgcn은 33관절×xyz(99) 좌표 입력에만 쓴다")
        return ActionSTGCN(num_classes, **cfg)
    return ActionTransformer(num_classes, input_size=frame_dim, **cfg)
