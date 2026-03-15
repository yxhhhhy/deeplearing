import torch
from torch import nn
from d2l import torch as d2l
import os
import random
from torch.nn import functional as F
import math

batch_size, num_steps = 32, 35


def load_imdb_manual(data_folder, batch_size, num_steps):
    """
    手动读取IMDB数据集
    """

    def read_imdb_folder(folder_path):
        """读取IMDB文件夹中的所有文本文件"""
        texts = []
        labels = []

        # 遍历正面和负面评论文件夹
        for label, label_name in enumerate(['neg', 'pos']):
            folder = os.path.join(folder_path, label_name)
            if not os.path.exists(folder):
                print(f"文件夹不存在: {folder}")
                continue

            print(f"正在读取 {label_name} 文件夹...")
            for filename in os.listdir(folder):
                if filename.endswith('.txt'):
                    file_path = os.path.join(folder, filename)
                    with open(file_path, 'r', encoding='utf-8') as f:
                        text = f.read().strip()
                        texts.append(text)
                        labels.append(label)

        return texts, labels

    # 读取训练集
    print("读取训练集...")
    train_texts, train_labels = read_imdb_folder(os.path.join(data_folder, 'train'))

    print(f"训练集大小: {len(train_texts)}")
    print(f"正面评论数: {sum(train_labels)}")
    print(f"负面评论数: {len(train_labels) - sum(train_labels)}")

    # 简单分词（按单词）
    tokens = [text.lower().split() for text in train_texts]

    # 构建词汇表（限制词汇表大小）
    vocab = d2l.Vocab(tokens, min_freq=5, reserved_tokens=['<pad>', '<unk>'])
    print(f"词汇表大小: {len(vocab)}")

    # 将文本转换为索引
    features = []
    for tokens_i in tokens:
        indices = [vocab[token] for token in tokens_i]
        # 截断或填充到固定长度
        if len(indices) > num_steps:
            indices = indices[:num_steps]
        else:
            indices = indices + [vocab['<pad>']] * (num_steps - len(indices))
        features.append(indices)

    # 转换为tensor
    features = torch.tensor(features)
    labels = torch.tensor(train_labels)

    # 创建数据迭代器
    dataset = torch.utils.data.TensorDataset(features, labels)
    train_iter = torch.utils.data.DataLoader(dataset, batch_size, shuffle=True)

    return train_iter, vocab


# 使用函数
data_path = r'C:\Users\86175\Desktop\deep learning\RNN\aclImdb'

train_iter, vocab = load_imdb_manual(data_path, batch_size, num_steps)
for x,y in train_iter:
    print(x[0])
nums_hiddens=256
rnn_layer=nn.RNN(len(vocab),nums_hiddens)
state=torch.zeros((1,batch_size,nums_hiddens))

class RNNModel(nn.Module):
    """循环神经网络模型"""
    def __init__(self, rnn_layer, vocab_size, **kwargs):
        super(RNNModel, self).__init__(**kwargs)
        self.rnn = rnn_layer
        self.vocab_size = vocab_size
        self.num_hiddens = self.rnn.hidden_size
        # 如果RNN是双向的（之后将介绍），num_directions应该是2，否则应该是1
        if not self.rnn.bidirectional:
            self.num_directions = 1
            self.linear = nn.Linear(self.num_hiddens, self.vocab_size)
        else:
            self.num_directions = 2
            self.linear = nn.Linear(self.num_hiddens * 2, self.vocab_size)

    def forward(self, inputs, state):
        X = F.one_hot(inputs.T.long(), self.vocab_size)
        X = X.to(torch.float32)
        Y, state = self.rnn(X, state)
        # 全连接层首先将Y的形状改为(时间步数*批量大小,隐藏单元数)
        # 它的输出形状是(时间步数*批量大小,词表大小)。
        output = self.linear(Y.reshape((-1, Y.shape[-1])))
        return output, state

    def begin_state(self, device, batch_size=1):
        if not isinstance(self.rnn, nn.LSTM):
            # nn.GRU以张量作为隐状态
            return  torch.zeros((self.num_directions * self.rnn.num_layers,
                                 batch_size, self.num_hiddens),
                                device=device)
        else:
            # nn.LSTM以元组作为隐状态
            return (torch.zeros((
                self.num_directions * self.rnn.num_layers,
                batch_size, self.num_hiddens), device=device),
                    torch.zeros((
                        self.num_directions * self.rnn.num_layers,
                        batch_size, self.num_hiddens), device=device))


batch_size = 32
num_steps = 35
num_epochs = 50  # 训练轮数
learning_rate = 1.0
num_hiddens = 256
num_layers = 2
device = torch.device('cuda' if torch.cuda.isavailable() else 'cpu')

# 1. 加载数据
corpus, vocab = d2l.load_corpus_time_machine(max_tokens=10000)
vocab_size = len(vocab)
train_iter = d2l.seq_data_iter_random(corpus, batch_size, num_steps)

print(f"词汇表大小: {vocab_size}")
print(f"设备: {device}")

# 2. 创建RNN层和模型
rnn_layer = nn.RNN(vocab_size, num_hiddens, num_layers)
model = RNNModel(rnn_layer, vocab_size)
model = model.to(device)


# 3. 定义预测函数（用于评估）
def predict_ch8(prefix, num_preds, model, vocab, device):
    """在prefix后面生成新字符"""
    state = model.begin_state(device=device, batch_size=1)
    outputs = [vocab[prefix[0]]]

    # 预热期：将prefix传入模型，更新state
    for i in range(len(prefix) - 1):
        X = torch.tensor([outputs[-1]], device=device).reshape(1, 1)
        Y, state = model(X, state)

    # 开始预测
    for _ in range(num_preds):
        X = torch.tensor([outputs[-1]], device=device).reshape(1, 1)
        Y, state = model(X, state)
        outputs.append(int(Y.argmax(dim=1).reshape(1)))

    return ''.join([vocab.idx_to_token[i] for i in outputs])


# 4. 训练函数
def train_epoch(model, train_iter, loss_fn, optimizer, device):
    """训练一个epoch"""
    state = None
    total_loss = 0
    batch_count = 0

    for X, y in train_iter:
        X, y = X.to(device), y.to(device)

        # 初始化或分离状态
        if state is None:
            state = model.begin_state(device=device, batch_size=batch_size)
        else:
            # 分离状态，避免梯度传播太长
            if isinstance(state, tuple):  # LSTM
                state = (state[0].detach(), state[1].detach())
            else:  # RNN, GRU
                state = state.detach()

        # 前向传播
        output, state = model(X, state)

        # 计算损失
        # output形状: (batch_size * num_steps, vocab_size)
        # y形状: (batch_size, num_steps)，需要reshape
        loss = loss_fn(output, y.reshape(-1))

        # 反向传播
        optimizer.zero_grad()
        loss.backward()

        # 梯度裁剪（防止梯度爆炸）
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        batch_count += 1

    return total_loss / batch_count


# 5. 主训练循环
print("开始训练...")
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

# 用于记录训练过程
history = {'loss': [], 'ppl': []}

for epoch in range(num_epochs):
    # 训练
    model.train()
    avg_loss = train_epoch(model, train_iter, loss_fn, optimizer, device)

    # 计算困惑度
    perplexity = math.exp(avg_loss)

    history['loss'].append(avg_loss)
    history['ppl'].append(perplexity)

    # 每10个epoch打印一次
    if (epoch + 1) % 10 == 0:
        print(f'Epoch {epoch + 1}/{num_epochs}')
        print(f'平均损失: {avg_loss:.4f}, 困惑度: {perplexity:.2f}')

        # 生成一些文本看看效果
        model.eval()
        with torch.no_grad():
            pred = predict_ch8('the time ', 50, model, vocab, device)
        print(f'生成文本: {pred}')
        print('-' * 50)

# 6. 最终评估
model.eval()
print("\n最终生成结果:")
with torch.no_grad():
    pred = predict_ch8('the time machine ', 200, model, vocab, device)
print(pred)

# 7. 保存模型
torch.save({
    'model_state_dict': model.state_dict(),
    'vocab': vocab,
    'epoch': num_epochs,
}, 'rnn_model.pth')
print("\n模型已保存到 rnn_model.pth")