# Підключаємо необхідні бібліотеки
# reticulate дозволяє запускати Python-код всередині R
library(reticulate)
library(igraph)
library(ggraph)
library(ggplot2)
library(dplyr)
library(caret)

# Вказуємо шлях до Python-віртуального середовища
# Це потрібно, щоб R використовував саме той Python, де встановлені torch і PyG
venv_path <- file.path(Sys.getenv("USERPROFILE"), ".venvs", "r-gnn")
reticulate::use_virtualenv(venv_path, required = TRUE)

# Створення графа та підготовка даних у Python
py_run_string("
import networkx as nx
import torch
from torch_geometric.data import Data
import numpy as np

# Використовуємо стандартний граф Karate Club
# Це популярний датасет для задач класифікації вузлів
G = nx.karate_club_graph()

# Обчислюємо ознаки вузлів
# degree — кількість сусідів (важливість вузла)
deg = np.array([d for _, d in G.degree()], dtype=np.float32).reshape(-1,1)

# clustering coefficient — наскільки вузол входить у щільні групи
clu = np.array([nx.clustering(G, i) for i in range(G.number_of_nodes())], dtype=np.float32).reshape(-1,1)

# Об'єднуємо ознаки в одну матрицю
x = np.hstack([deg, clu])

# Нормалізуємо ознаки, щоб модель краще навчалась
# Це важливо, бо різні масштаби можуть погіршити навчання
x = (x - x.mean(0)) / (x.std(0) + 1e-6)

# Формуємо мітки класів
# У графі є дві групи (клуби)
labels = []
for i in range(G.number_of_nodes()):
    club = G.nodes[i]['club']
    labels.append(0 if club == 'Mr. Hi' else 1)

y = np.array(labels, dtype=np.int64)

# Формуємо список ребер у форматі PyTorch Geometric
edge_index = np.array(list(G.edges())).T

# Додаємо зворотні ребра
# Це потрібно, бо GNN працює з неорієнтованими графами
rev = edge_index[[1,0], :]
edge_index = np.concatenate([edge_index, rev], axis=1)

# Перетворюємо дані у тензори PyTorch
x_t = torch.tensor(x, dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.long)
edge_index_t = torch.tensor(edge_index, dtype=torch.long)

# Створюємо об'єкт Data — стандартний формат для PyG
data = Data(x=x_t, edge_index=edge_index_t, y=y_t)

# Ділимо вузли на train/val/test
# Це потрібно для коректної оцінки моделі
n = y_t.size(0)
perm = torch.randperm(n)

n_train = int(0.6*n)
n_val = int(0.2*n)

train_idx = perm[:n_train]
val_idx = perm[n_train:n_train+n_val]
test_idx = perm[n_train+n_val:]

# Створюємо маски (булеві вектори)
# Вони показують, які вузли належать до якої вибірки
data.train_mask = torch.zeros(n, dtype=torch.bool)
data.train_mask[train_idx] = True

data.val_mask = torch.zeros(n, dtype=torch.bool)
data.val_mask[val_idx] = True

data.test_mask = torch.zeros(n, dtype=torch.bool)
data.test_mask[test_idx] = True
")

# Створення та навчання GCN моделі
py_run_string("
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv

# Визначаємо архітектуру GCN
class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout=0.3):
        super().__init__()
        # Перший графовий шар
        self.conv1 = GCNConv(in_dim, hidden)
        # Другий шар (вихідний)
        self.conv2 = GCNConv(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index):
        # Передача через перший шар
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        
        # Dropout для зменшення перенавчання
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Вихідний шар
        x = self.conv2(x, edge_index)
        return x

# Ініціалізація моделі
model = GCN(in_dim=data.x.size(1), hidden=16, out_dim=int(data.y.max().item()+1))

# Оптимізатор
opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

# Функція одного кроку (train/val/test)
def step(split='train'):
    model.train() if split=='train' else model.eval()
    
    # Вибір маски
    mask = data.train_mask if split=='train' else (data.val_mask if split=='val' else data.test_mask)

    with torch.set_grad_enabled(split=='train'):
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[mask], data.y[mask])

        # Оновлюємо ваги тільки під час навчання
        if split=='train':
            opt.zero_grad()
            loss.backward()
            opt.step()

    # Обчислюємо передбачення
    pred = logits.argmax(dim=-1)
    acc = (pred[mask] == data.y[mask]).float().mean().item()

    return loss.item(), acc, pred, logits.detach()

# Зберігаємо найкращу модель за валідацією
best_val = 0.0
best_state = None

for epoch in range(1, 401):
    tr_loss, tr_acc, _, _ = step('train')
    vl_loss, vl_acc, _, _ = step('val')

    if vl_acc > best_val:
        best_val = vl_acc
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

# Відновлюємо найкращі ваги
if best_state is not None:
    model.load_state_dict(best_state)

# Оцінка на тесті
te_loss, te_acc, te_pred, te_logits = step('test')

# Отримуємо приховані представлення вузлів
model.eval()
with torch.no_grad():
    h1 = model.conv1(data.x, data.edge_index)
    h1 = F.relu(h1).cpu().numpy()

# Передаємо результати назад у R
pred_all = te_pred.cpu().numpy()
y_all = data.y.cpu().numpy()
")

# Отримуємо дані з Python у R
pred_all <- py_eval("pred_all.tolist()")
y_all    <- py_eval("y_all.tolist()")
edge_idx <- py_eval("data.edge_index.cpu().numpy().tolist()")
h1       <- py_eval("h1.tolist()")

# Формуємо таблицю ребер
# +1 тому що в R індексація з 1, а в Python з 0
edges <- data.frame(
  from = unlist(edge_idx[[1]]) + 1L,
  to   = unlist(edge_idx[[2]]) + 1L
)

# Створюємо граф для візуалізації
g <- graph_from_data_frame(edges, directed = FALSE,
                           vertices = data.frame(name = 1:length(y_all)))

# Створюємо layout (розташування вузлів)
set.seed(42)
lay <- create_layout(g, layout = "fr")

# Додаємо істинні та передбачені класи
lay$y_true <- factor(unlist(y_all))
lay$y_pred <- factor(unlist(pred_all))

df_nodes <- lay

# Візуалізація істинних класів
p_true <- ggraph(lay) +
  geom_edge_link(alpha = .2) +
  geom_node_point(aes(color = y_true), size = 4) +
  ggtitle("True labels") +
  theme_graph()

# Візуалізація передбачень GCN
p_pred <- ggraph(lay) +
  geom_edge_link(alpha = .2) +
  geom_node_point(aes(color = y_pred), size = 4) +
  ggtitle("GCN predictions") +
  theme_graph()

p_true
p_pred

# Створення та навчання GAT моделі
py_run_string("
from torch_geometric.nn import GATConv

# GAT використовує механізм уваги
class GAT(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, heads=4, dropout=0.4):
        super().__init__()
        
        # Перший шар з кількома головами уваги
        self.gat1 = GATConv(in_dim, hidden, heads=heads, dropout=dropout)
        
        # Другий шар
        self.gat2 = GATConv(hidden*heads, out_dim, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat2(x, edge_index)
        return x

gat = GAT(in_dim=data.x.size(1), hidden=8, out_dim=int(data.y.max().item()+1))
opt2 = torch.optim.Adam(gat.parameters(), lr=0.01, weight_decay=5e-4)

best_val, best_state = 0.0, None

# Навчання GAT
for epoch in range(1, 401):
    gat.train()
    logits = gat(data.x, data.edge_index)
    loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])

    opt2.zero_grad()
    loss.backward()
    opt2.step()

    gat.eval()
    with torch.no_grad():
        logits = gat(data.x, data.edge_index)
        pred = logits.argmax(-1)
        val_acc = (pred[data.val_mask]==data.y[data.val_mask]).float().mean().item()

    if val_acc > best_val:
        best_val = val_acc
        best_state = {k: v.cpu().clone() for k, v in gat.state_dict().items()}

if best_state is not None:
    gat.load_state_dict(best_state)

# Тестування
with torch.no_grad():
    logits = gat(data.x, data.edge_index)
    pred = logits.argmax(-1)
    test_acc = (pred[data.test_mask]==data.y[data.test_mask]).float().mean().item()

gat_pred = pred.cpu().numpy()
")

# Отримуємо результати GAT
gat_pred <- py_eval("gat_pred.tolist()")

lay$y_pred_gat <- factor(unlist(gat_pred))

# Візуалізація GAT
p_gat <- ggraph(lay) +
  geom_edge_link(alpha = .2) +
  geom_node_point(aes(color = y_pred_gat), size = 4) +
  ggtitle("GAT predictions") +
  theme_graph()

p_gat

# Обчислення метрик
tab_gcn <- table(True = df_nodes$y_true, Pred = df_nodes$y_pred)
tab_gat <- table(True = df_nodes$y_true, Pred = df_nodes$y_pred_gat)

# Accuracy — частка правильних передбачень
gcn_acc <- sum(diag(tab_gcn)) / sum(tab_gcn)
gat_acc <- sum(diag(tab_gat)) / sum(tab_gat)

# Macro-F1 — середнє F1 по всіх класах
macro_f1 <- function(tab) {
  classes <- intersect(rownames(tab), colnames(tab))
  f1s <- sapply(classes, function(cl){
    TP <- tab[cl, cl]
    FP <- sum(tab[, cl]) - TP
    FN <- sum(tab[cl, ]) - TP
    if ((2*TP + FP + FN) == 0) return(0)
    (2*TP) / (2*TP + FP + FN)
  })
  mean(f1s)
}

cat(sprintf("Accuracy: GCN=%.3f | GAT=%.3f\n", gcn_acc, gat_acc))
cat(sprintf("Macro-F1: GCN=%.3f | GAT=%.3f\n", macro_f1(tab_gcn), macro_f1(tab_gat)))