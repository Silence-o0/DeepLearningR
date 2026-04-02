# Підключаємо бібліотеку для інтеграції R та Python
library(reticulate)

# Вказуємо шлях до віртуального середовища Python
# Це потрібно, щоб використовувати правильні версії бібліотек (torch, torch_geometric)
venv_path <- file.path(Sys.getenv("USERPROFILE"), ".venvs", "r-gnn")
reticulate::use_virtualenv(venv_path, required = TRUE)

# Запускаємо Python-код всередині R
py_run_string("
import networkx as nx
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
import numpy as np

# Створюємо граф Karate Club
# Це невеликий соціальний граф для тестування алгоритмів
G = nx.karate_club_graph()

# Формуємо ознаки вузлів
# degree — кількість зв'язків вузла
deg = np.array([d for _, d in G.degree()], dtype=np.float32).reshape(-1,1)

# clustering coefficient — наскільки вузол входить у локальні кластери
clu = np.array([nx.clustering(G, i) for i in range(G.number_of_nodes())], dtype=np.float32).reshape(-1,1)

# Об'єднуємо ознаки в одну матрицю
x = np.hstack([deg, clu])

# Нормалізація ознак для стабільного навчання моделі
x = (x - x.mean(0)) / (x.std(0) + 1e-6)

# Формуємо мітки класів (2 класи)
labels = [0 if G.nodes[i]['club'] == 'Mr. Hi' else 1 for i in range(G.number_of_nodes())]
y = np.array(labels, dtype=np.int64)

# Формуємо ребра графа
edge_index = np.array(list(G.edges())).T

# Додаємо зворотні ребра, щоб граф був неорієнтований для GNN
rev = edge_index[[1,0], :]
edge_index = np.concatenate([edge_index, rev], axis=1)

# Перетворюємо дані у формат PyTorch
x_t = torch.tensor(x, dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.long)
edge_index_t = torch.tensor(edge_index, dtype=torch.long)

# Визначаємо модель GCN
class GCN(nn.Module):
    def __init__(self, in_dim, hidden, out_dim, dropout=0.3):
        super().__init__()
        self.conv1 = GCNConv(in_dim, hidden)
        self.conv2 = GCNConv(hidden, out_dim)
        self.dropout = dropout

    def forward(self, x, edge_index):
        # Перший шар + активація
        x = self.conv1(x, edge_index)
        x = F.relu(x)

        # Dropout для боротьби з перенавчанням
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Вихідний шар
        x = self.conv2(x, edge_index)
        return x

# Функція створення різних розбиттів (split)
# Використання seed дозволяє отримувати різні, але відтворювані розбиття
def make_masks(n, seed, train_ratio=0.6, val_ratio=0.2):
    torch.manual_seed(seed)
    perm = torch.randperm(n)

    n_train = int(train_ratio * n)
    n_val   = int(val_ratio * n)

    # Ініціалізуємо маски
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask   = torch.zeros(n, dtype=torch.bool)
    test_mask  = torch.zeros(n, dtype=torch.bool)

    # Розподіляємо вузли по вибірках
    train_mask[perm[:n_train]]            = True
    val_mask[perm[n_train:n_train+n_val]] = True
    test_mask[perm[n_train+n_val:]]       = True

    return train_mask, val_mask, test_mask

# Функція навчання GCN
def train_gcn(data, epochs=400):
    model = GCN(in_dim=data.x.size(1), hidden=16, out_dim=int(data.y.max().item()+1))
    opt   = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_val_acc, best_state = 0.0, None

    for epoch in range(1, epochs+1):
        # Навчання
        model.train()
        logits = model(data.x, data.edge_index)
        loss   = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])

        opt.zero_grad()
        loss.backward()
        opt.step()

        # Валідація
        model.eval()
        with torch.no_grad():
            logits  = model(data.x, data.edge_index)
            pred    = logits.argmax(-1)
            val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()

        # Зберігаємо найкращу модель
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state   = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Відновлюємо найкращі ваги
    model.load_state_dict(best_state)

    # Отримуємо фінальні передбачення
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        pred   = logits.argmax(-1)

    return pred, data.y

# Обчислення Macro-F1
# Рахуємо F1 для кожного класу і усереднюємо
def macro_f1_py(pred, y, mask):
    pred_m = pred[mask].numpy()
    y_m    = y[mask].numpy()

    classes = np.unique(y_m)
    f1s = []

    for cl in classes:
        TP = ((pred_m == cl) & (y_m == cl)).sum()
        FP = ((pred_m == cl) & (y_m != cl)).sum()
        FN = ((pred_m != cl) & (y_m == cl)).sum()

        denom = 2*TP + FP + FN
        f1s.append((2*TP / denom) if denom > 0 else 0.0)

    return float(np.mean(f1s))

# Використовуємо кілька різних seed
# Це дозволяє оцінити стабільність моделі
seeds = [42, 123, 777]
results = []

for seed in seeds:
    train_mask, val_mask, test_mask = make_masks(y_t.size(0), seed)

    # Створюємо новий Data об'єкт для кожного split
    data = Data(x=x_t, edge_index=edge_index_t, y=y_t)
    data.train_mask = train_mask
    data.val_mask   = val_mask
    data.test_mask  = test_mask

    pred, y_true = train_gcn(data)

    # Обчислюємо метрики на тестовій вибірці
    acc = (pred[test_mask] == y_true[test_mask]).float().mean().item()
    f1  = macro_f1_py(pred, y_true, test_mask)

    results.append({
        'seed': seed,
        'acc':  acc,
        'f1':   f1,
        'n_train': int(train_mask.sum()),
        'n_val':   int(val_mask.sum()),
        'n_test':  int(test_mask.sum())
    })

    print(f'Seed {seed}: Acc={acc:.3f} | F1={f1:.3f}')

# Передаємо результати в R
accs = [r['acc'] for r in results]
f1s  = [r['f1']  for r in results]
")

# Отримуємо результати з Python
results_py <- py_eval("results")
accs <- unlist(py_eval("accs"))
f1s  <- unlist(py_eval("f1s"))
seeds <- c(42, 123, 777)

# Формуємо таблицю результатів
df_results <- data.frame(
  seed = seeds,
  acc  = accs,
  f1   = f1s
)

# Обчислюємо середні значення та стандартне відхилення
mean_acc <- mean(accs)
sd_acc   <- sd(accs)

mean_f1  <- mean(f1s)
sd_f1    <- sd(f1s)

cat("\nРезультати по кожному split\n")
print(df_results)

cat(sprintf("\nУсереднені метрики\n"))
cat(sprintf("Accuracy:  mean=%.3f | std=%.3f\n", mean_acc, sd_acc))
cat(sprintf("Macro-F1:  mean=%.3f | std=%.3f\n", mean_f1,  sd_f1))

# Робимо висновок про стабільність моделі
# Якщо std малий — модель стабільна
cat("\nВисновок\n")
if (sd_acc < 0.05 && sd_f1 < 0.05) {
  cat("Модель стабільна: результати майже не залежать від вибору train/test split.\n")
} else {
  cat("Модель нестабільна: результати сильно залежать від вибору split.\n")
}

# Візуалізація результатів
library(ggplot2)

# Перетворюємо дані у довгий формат
df_long <- data.frame(
  seed   = rep(factor(seeds), 2),
  metric = c(rep("Accuracy", 3), rep("Macro-F1", 3)),
  value  = c(accs, f1s)
)

# Дані для середніх значень
df_mean <- data.frame(
  metric = c("Accuracy", "Macro-F1"),
  mean   = c(mean_acc, mean_f1),
  sd     = c(sd_acc, sd_f1)
)

# Будуємо графік
p_splits <- ggplot() +
  geom_col(data = df_mean, aes(x = metric, y = mean, fill = metric),
           width = 0.5, alpha = 0.7) +
  geom_errorbar(data = df_mean,
                aes(x = metric, ymin = mean - sd, ymax = mean + sd),
                width = 0.15, linewidth = 1) +
  geom_point(data = df_long, aes(x = metric, y = value, shape = seed),
             size = 3, position = position_jitter(width = 0.05)) +
  scale_y_continuous(limits = c(0, 1)) +
  labs(title = "Порівняння split-стратегій (GCN, 3 seeds)",
       subtitle = "Стовпці показують середнє та стандартне відхилення, точки — окремі запуски",
       x = NULL, y = "Значення метрики") +
  theme_minimal(base_size = 13) +
  theme(legend.position = "bottom")

# Зберігаємо графік у файл
ggsave("lab3_splits.png", plot = p_splits, width = 7, height = 5, dpi = 150)