# Підключення бібліотек для візуалізації, обробки даних та нейронних мереж
library(ggplot2)
library(dplyr)
library(tidyr)
library(gridExtra)
library(purrr)
library(magrittr)
library(torch)
library(R6)

# Фіксуємо seed для відтворюваності результатів
set.seed(42)

# Створення середовища GridWorld 5x5
# n — розмір сітки, holes — координати ям з штрафом -1,
# goal — координата цілі з винагородою +1
make_gridworld <- function(n=5L, holes=list(c(2,2), c(1,3)), goal=c(4,4)) {
  env <- list()
  env$n <- n
  env$holes <- holes
  env$goal <- goal
  env$state <- c(0,0)
  
  # Функція кроку: приймає дію (1=вгору, 2=вниз, 3=вліво, 4=вправо)
  # обчислює новий стан, винагороду і ознаку завершення епізоду
  env$step <- function(action) {
    s <- env$state
    s_new <- s
    if (action==1) s_new[2] <- s_new[2]+1
    if (action==2) s_new[2] <- s_new[2]-1
    if (action==3) s_new[1] <- s_new[1]-1
    if (action==4) s_new[1] <- s_new[1]+1
    # вихід за межі сітки не змінює позицію
    if (any(s_new<0) || any(s_new>=(env$n))) s_new <- s
    env$state <<- s_new
    r <- -0.01
    done <- FALSE
    # потрапляння в яму — штраф -1 і завершення епізоду
    for (h in env$holes) if (all(s_new==h)) { r <- -1; done <- TRUE }
    # досягнення цілі — винагорода +1 і завершення епізоду
    if (all(s_new==env$goal)) { r <- 1; done <- TRUE }
    list(state=s_new, reward=r, done=done)
  }
  
  # Скидання середовища — агент повертається на старт (0,0)
  env$reset <- function() { env$state <<- c(0,0); env$state }
  env
}

# Ініціалізація середовища
env <- make_gridworld()

# Перетворення координат (x,y) в лінійний індекс Q-таблиці (1..25)
S_to_i <- function(s, n=env$n) s[1] + s[2]*n + 1L

# Розмір простору станів і дій
nS <- env$n * env$n
nA <- 4L

# Ініціалізація Q-таблиці нулями: 25 станів x 4 дії
Q  <- matrix(0, nrow=nS, ncol=nA)

# Epsilon-greedy стратегія вибору дії:
# з ймовірністю eps — випадкова дія (дослідження),
# інакше — жадібна дія з найвищим Q-значенням (експлуатація)
epsilon_greedy <- function(q_row, eps=0.1) {
  if (runif(1) < eps) sample(1:nA, 1) else which.max(q_row)
}

# Навчання Q-learning
# alpha — швидкість навчання, gamma — коефіцієнт дисконтування,
# eps_decay — коефіцієнт зменшення epsilon після кожного епізоду
qlearn_train <- function(episodes=1000, alpha=0.2, gamma=0.99, eps=0.2, eps_decay=0.995){
  rewards <- numeric(episodes)
  for (ep in 1:episodes){
    s    <- env$reset()
    done <- FALSE; G <- 0; steps <- 0
    while(!done && steps < 200){
      si  <- S_to_i(s)
      a   <- epsilon_greedy(Q[si,], eps)
      tr  <- env$step(a)
      s2  <- tr$state; r <- tr$reward; done <- tr$done
      si2 <- S_to_i(s2)
      # TD-оновлення: Q(s,a) += alpha * (r + gamma*max Q(s') - Q(s,a))
      td  <- r + gamma*max(Q[si2,]) - Q[si,a]
      Q[si,a] <<- Q[si,a] + alpha*td
      s <- s2; G <- G + r; steps <- steps + 1
    }
    rewards[ep] <- G
    # поступове зменшення epsilon — перехід від дослідження до експлуатації
    eps <- max(0.01, eps*eps_decay)
  }
  rewards
}

rewards <- qlearn_train(episodes=1000)

# Побудова теплової карти цінностей V(s) = max_a Q(s,a)
# яскравіший колір = вищі цінності = стани ближчі до цілі
plot_value_heatmap <- function(Q, n=env$n, file="lab5prac_value_heatmap.png"){
  V  <- apply(Q, 1, max)
  df <- data.frame(
    x = rep(0:(n-1), each=n),
    y = rep(0:(n-1), times=n),
    V = V
  )
  p <- ggplot(df, aes(x, y, fill=V)) +
    geom_tile(color="grey95") +
    scale_fill_viridis_c() +
    coord_equal() +
    theme_minimal() +
    ggtitle("Value heatmap V(s)=max_a Q(s,a)")
  ggsave(file, p, width=5, height=5, dpi=200)
  p
}

# Побудова карти жадібної політики — стрілки показують
# найкращу дію в кожному стані за навченою Q-таблицею
plot_policy <- function(Q, n=env$n, file="lab5prac_policy_arrows.png"){
  # для кожного стану обираємо дію з максимальним Q-значенням
  bestA <- max.col(Q, ties.method="first")
  df    <- data.frame(
    x = rep(0:(n-1), each=n),
    y = rep(0:(n-1), times=n),
    a = bestA
  )
  # перетворюємо номер дії на вектор зміщення для малювання стрілки
  arrow_vec <- function(a) switch(a, c(0,0.35), c(0,-0.35), c(-0.35,0), c(0.35,0))
  df$dx <- sapply(df$a, function(a) arrow_vec(a)[1])
  df$dy <- sapply(df$a, function(a) arrow_vec(a)[2])
  p <- ggplot(df, aes(x, y)) +
    geom_tile(fill="white", color="grey85") +
    geom_segment(aes(xend=x+dx, yend=y+dy), arrow=arrow(length=unit(0.15,"cm"))) +
    coord_equal() + theme_minimal() +
    ggtitle("Greedy policy arrows")
  ggsave(file, p, width=5, height=5, dpi=200)
  p
}

# Генеруємо і зберігаємо три візуалізації Q-learning
p1 <- plot_value_heatmap(Q)
p2 <- plot_policy(Q)
p3 <- ggplot(data.frame(ep=1:length(rewards), R=rewards), aes(ep, R)) +
  geom_line() + theme_minimal() + ggtitle("Episode returns (Q-learning)")
ggsave("lab5prac_learning_curve.png", p3, width=6, height=3.5, dpi=200)

# One-hot кодування стану: перетворює індекс стану на вектор (1, nS)
# де 1 стоїть на позиції i — вхід для нейронної мережі
one_hot <- function(i, n=nS){
  v    <- rep(0, n)
  v[i] <- 1
  torch_tensor(v)$unsqueeze(1L)
}

# Розмір прихованого шару MLP
k <- 64L

# Визначення архітектури політики REINFORCE: MLP з двома лінійними шарами
# Вхід: one-hot вектор стану (1, 25)
# Прихований шар: 64 нейрони з активацією ReLU
# Вихід: логіти для 4 дій (1, 4)
policy <- nn_module(
  initialize = function(){
    self$fc1 <- nn_linear(nS, k)
    self$fc2 <- nn_linear(k, nA)
  },
  forward = function(x){
    x |> self$fc1() |> nnf_relu() |> self$fc2()
  }
)

# Ініціалізація мережі та оптимізатора Adam з lr=0.01
net   <- policy()
optim <- optim_adam(net$parameters, lr=1e-2)

# Генерація одного епізоду за поточною політикою мережі
# Повертає дії, дисконтовані повернення G(t) і логіти для кожного кроку
sample_episode <- function(gamma=0.99, max_steps=200){
  s          <- env$reset(); done <- FALSE
  actions    <- c(); rewards_ep <- c(); logits_list <- list()
  steps      <- 0
  while(!done && steps < max_steps){
    si      <- S_to_i(s)
    x       <- one_hot(si)
    logits  <- net(x)
    # перетворюємо логіти в ймовірності через softmax
    probs   <- nnf_softmax(logits, dim=2)
    # семплюємо дію через base R — уникаємо проблем з 0-індексами torch
    probs_r <- as.numeric(probs)
    a       <- sample(1:nA, 1, prob=probs_r)
    tr      <- env$step(a)
    actions    <- c(actions, a)
    rewards_ep <- c(rewards_ep, tr$reward)
    logits_list[[length(logits_list)+1]] <- logits
    s <- tr$state; done <- tr$done; steps <- steps + 1
  }
  # обчислення дисконтованих повернень G(t) з кінця епізоду
  G   <- numeric(length(rewards_ep))
  run <- 0
  for (t in rev(seq_along(rewards_ep))){
    run  <- rewards_ep[t] + gamma*run
    G[t] <- run
  }
  list(actions=actions, returns=G, logits=logits_list, Rtot=sum(rewards_ep))
}

# Навчання REINFORCE (policy gradient):
# для кожного епізоду обчислюємо градієнт логарифму ймовірності дії,
# зважений на дисконтоване повернення G(t) — збільшуємо ймовірність
# дій що призвели до вищої нагороди
reinforce_train <- function(episodes=800, gamma=0.99){
  hist <- numeric(episodes)
  for (ep in 1:episodes){
    optim$zero_grad()
    traj <- sample_episode(gamma=gamma)
    loss <- torch_tensor(0, requires_grad=TRUE)
    for (t in seq_along(traj$actions)){
      logits   <- traj$logits[[t]]
      logp     <- nnf_log_softmax(logits, dim=2)
      a_idx    <- traj$actions[t]
      # log-ймовірність обраної дії
      selected <- logp[1, a_idx]
      # REINFORCE: мінімізуємо від'ємний зважений log-градієнт
      loss     <- loss - selected * traj$returns[t]
    }
    loss$backward()
    optim$step()
    hist[ep] <- traj$Rtot
  }
  hist
}

hist_R <- reinforce_train(episodes=800)
p4 <- ggplot(data.frame(ep=1:length(hist_R), R=hist_R), aes(ep, R)) +
  geom_line() + theme_minimal() + ggtitle("REINFORCE: episode return")
ggsave("lab5prac_reinforce_curve.png", p4, width=6, height=3.5, dpi=200)

# Буфер досвіду для DQN (Experience Replay)
# зберігає переходи (s, a, r, s', done) і дозволяє семплювати
# випадкові батчі для навчання — розриває кореляцію між послідовними кроками
ExpReplay <- R6Class("ExpReplay",
                     public = list(
                       buf = NULL, cap = 10000L,
                       initialize = function(cap=10000L){ self$cap <- cap; self$buf <- list() },
                       # додаємо новий перехід; якщо буфер повний — видаляємо найстаріший
                       push = function(s,a,r,s2,d){
                         if (length(self$buf) >= self$cap) self$buf <- self$buf[-1]
                         self$buf <- append(self$buf, list(list(s=s,a=a,r=r,s2=s2,d=d)))
                       },
                       # випадкова вибірка batch переходів з буфера
                       sample = function(batch=64L){
                         idx <- sample(length(self$buf), min(batch, length(self$buf)))
                         self$buf[idx]
                       }
                     )
)

# Архітектура DQN: MLP 25 -> 128 -> 4
# більший прихований шар ніж у REINFORCE для кращої апроксимації Q-функції
dqn_net <- nn_module(
  initialize = function(){
    self$fc1 <- nn_linear(nS, 128)
    self$fc2 <- nn_linear(128, nA)
  },
  forward = function(x){ x |> self$fc1() |> nnf_relu() |> self$fc2() }
)

# policy_net — мережа що навчається
# target_net — копія для стабільних цільових значень Беллмана;
# синхронізується з policy_net кожні target_sync епізодів
policy_net <- dqn_net()
target_net <- dqn_net()
target_net$load_state_dict(policy_net$state_dict())
optimizer  <- optim_adam(policy_net$parameters, lr=1e-3)
replay     <- ExpReplay$new(20000L)

# Epsilon-greedy для DQN через нейромережу:
# при випадковому виборі — sample(), інакше — argmax Q-значень мережі
epsilon_greedy_nn <- function(s, eps=0.1){
  if (runif(1) < eps) return(sample(1:nA, 1))
  with_no_grad({
    q <- policy_net(one_hot(S_to_i(s)))
  })
  which.max(as.numeric(q))
}

# Навчання DQN:
# на кожному кроці зберігаємо перехід в буфер і семплюємо батч для оновлення
# цільові Q-значення обчислюються через target_net (стабільніше ніж policy_net)
# target_sync — кожні скільки епізодів синхронізувати target_net з policy_net
dqn_train <- function(episodes=600, gamma=0.99, batch=64,
                      eps=0.3, eps_decay=0.995, target_sync=50){
  returns <- numeric(episodes)
  for (ep in 1:episodes){
    s <- env$reset(); done <- FALSE; G <- 0; steps <- 0
    while(!done && steps < 200){
      a  <- epsilon_greedy_nn(s, eps)
      tr <- env$step(a)
      # зберігаємо перехід в буфер досвіду
      replay$push(S_to_i(s), a, tr$reward, S_to_i(tr$state), as.integer(tr$done))
      s <- tr$state; G <- G + tr$reward; steps <- steps + 1
      
      batch_s <- replay$sample(batch)
      if (length(batch_s) >= batch){
        # формуємо батч тензорів станів, дій, винагород і наступних станів
        S_b  <- torch_cat(lapply(batch_s, function(x) one_hot(x$s)),  dim=1)
        S2_b <- torch_cat(lapply(batch_s, function(x) one_hot(x$s2)), dim=1)
        A_b  <- torch_tensor(sapply(batch_s, function(x) x$a), dtype=torch_long())$unsqueeze(2)
        R_b  <- torch_tensor(sapply(batch_s, function(x) x$r))
        D_b  <- torch_tensor(sapply(batch_s, function(x) x$d), dtype=torch_float())
        
        # Q-значення для обраних дій з policy_net
        Q_pred <- policy_net(S_b)$gather(2, A_b)$squeeze(2)
        
        # цільові значення Беллмана через target_net (без градієнту)
        # для термінальних станів (done=1) наступне Q не додається
        with_no_grad({
          Q_next <- target_net(S2_b)$amax(dim=2)
          target <- R_b + gamma * Q_next * (1 - D_b)
        })
        
        # MSE між передбаченими і цільовими Q-значеннями
        loss <- nnf_mse_loss(Q_pred, target)
        optimizer$zero_grad(); loss$backward(); optimizer$step()
      }
    }
    returns[ep] <- G
    eps <- max(0.05, eps*eps_decay)
    # синхронізація target_net з policy_net кожні target_sync епізодів
    if (ep %% target_sync == 0) target_net$load_state_dict(policy_net$state_dict())
  }
  returns
}

dqn_returns <- dqn_train()
p5 <- ggplot(data.frame(ep=1:length(dqn_returns), R=dqn_returns), aes(ep, R)) +
  geom_line() + theme_minimal() + ggtitle("DQN: episode return")
ggsave("lab5prac_dqn_curve.png", p5, width=6, height=3.5, dpi=200)