# =====================================================================
# nn_core.R : synthetic 32x32 digit data + a deep network in base R
# Architecture: 1024 -> H1 -> H2 -> 10  (two hidden layers)
# =====================================================================

glyph_rows <- list(
  c("01110","10001","10011","10101","11001","10001","01110"),  # 0
  c("00100","01100","00100","00100","00100","00100","01110"),  # 1
  c("01110","10001","00001","00010","00100","01000","11111"),  # 2
  c("11110","00001","00001","01110","00001","00001","11110"),  # 3
  c("00010","00110","01010","10010","11111","00010","00010"),  # 4
  c("11111","10000","11110","00001","00001","10001","01110"),  # 5
  c("00110","01000","10000","11110","10001","10001","01110"),  # 6
  c("11111","00001","00010","00100","01000","01000","01000"),  # 7
  c("01110","10001","10001","01110","10001","10001","01110"),  # 8
  c("01110","10001","10001","01111","00001","00010","01100")   # 9
)

glyphs <- lapply(glyph_rows, function(r) {
  do.call(rbind, lapply(strsplit(r, ""), function(ch) as.numeric(ch)))
})

despeckle_32 <- function(m) {
  m <- matrix(as.numeric(m), 32L, 32L)
  m[is.na(m)] <- 0
  pad <- matrix(0, 34L, 34L)
  pad[2:33, 2:33] <- m
  nb <- pad[1:32, 2:33] + pad[3:34, 2:33] +
    pad[2:33, 1:32] + pad[2:33, 3:34]
  out <- m
  out[m > 0.1 & nb == 0] <- 0
  out
}

prep_icon <- function(v, denoise = TRUE) {
  v_num <- suppressWarnings(as.numeric(v))
  if (length(v_num) != 1024L) {
    tmp <- numeric(1024L)
    k <- min(length(v_num), 1024L)
    if (k > 0L) tmp[seq_len(k)] <- v_num[seq_len(k)]
    v_num <- tmp
  }
  v_num[is.na(v_num)] <- 0
  m <- matrix(pmax(0, pmin(1, v_num)), 32L, 32L)
  
  if (isTRUE(denoise)) {
    m_clean <- despeckle_32(m)
    if (isTRUE(any(m_clean > 0.1))) m <- m_clean
  }
  
  raw_idx <- which(m > 0.1, arr.ind = TRUE)
  if (length(raw_idx) == 0L) return(rep(0, 1024L))
  idx <- matrix(raw_idx, ncol = 2L)
  if (nrow(idx) == 0L) return(rep(0, 1024L))
  
  r1 <- max(1L, min(32L, as.integer(min(idx[, 1]))))
  r2 <- max(1L, min(32L, as.integer(max(idx[, 1]))))
  c1 <- max(1L, min(32L, as.integer(min(idx[, 2]))))
  c2 <- max(1L, min(32L, as.integer(max(idx[, 2]))))
  if (r1 > r2 || c1 > c2) return(rep(0, 1024L))
  
  crop <- m[r1:r2, c1:c2, drop = FALSE]
  h <- nrow(crop)
  w <- ncol(crop)
  if (h < 1L || w < 1L) return(rep(0, 1024L))
  
  scale <- 20 / max(1L, max(h, w))
  nh <- max(1L, min(20L, as.integer(round(h * scale))))
  nw <- max(1L, min(20L, as.integer(round(w * scale))))
  
  ri <- pmin(h, pmax(1L, as.integer(round(seq(1, h, length.out = nh)))))
  ci <- pmin(w, pmax(1L, as.integer(round(seq(1, w, length.out = nw)))))
  small <- crop[ri, ci, drop = FALSE]
  
  out <- matrix(0, 32L, 32L)
  o_r <- floor((32L - nh) / 2) + 1L
  o_c <- floor((32L - nw) / 2) + 1L
  out[o_r:(o_r + nh - 1L), o_c:(o_c + nw - 1L)] <- small
  as.vector(out)
}

make_digit <- function(d, noise = 0.03) {
  d <- as.integer(d)
  stopifnot(length(d) == 1L, !is.na(d), d %in% 0:9)
  noise <- max(0, min(1, as.numeric(noise)))
  
  g <- glyphs[[d + 1L]]
  k <- sample(3:5, 1L)
  b <- kronecker(g, matrix(1, k, k))
  nr <- nrow(b); nc <- ncol(b)
  
  max_r0 <- max(0L, 32L - nr)
  r0 <- if (max_r0 == 0L) 0L else sample(0:max_r0, 1L)
  min_c0 <- min(2L, max(0L, 32L - nc))
  max_c0 <- max(min_c0, 32L - nc - 1L)
  c0 <- if (max_c0 == min_c0) min_c0 else sample(min_c0:max_c0, 1L)
  shear <- runif(1L, -0.45, 0.45)
  
  img <- matrix(0, 32L, 32L)
  for (i in seq_len(nr)) {
    sh <- round(shear * (i - nr / 2))
    rr <- r0 + i
    if (isTRUE(rr >= 1L && rr <= 32L)) {
      cols <- c0 + sh + seq_len(nc)
      ok <- cols >= 1L & cols <= 32L
      if (isTRUE(any(ok))) img[rr, cols[ok]] <- b[i, ok]
    }
  }
  
  dr <- sample(-2:2, 1L)
  dc <- sample(-2:2, 1L)
  if (isTRUE(dr != 0L || dc != 0L)) {
    tmp <- matrix(0, 32L, 32L)
    src_r <- seq_len(32L); dst_r <- src_r + dr
    keep_r <- dst_r >= 1L & dst_r <= 32L
    src_c <- seq_len(32L); dst_c <- src_c + dc
    keep_c <- dst_c >= 1L & dst_c <= 32L
    if (isTRUE(any(keep_r) && any(keep_c))) {
      tmp[dst_r[keep_r], dst_c[keep_c]] <-
        img[src_r[keep_r], src_c[keep_c], drop = FALSE]
    }
    img <- tmp
  }
  
  if (isTRUE(noise > 0)) {
    flip <- matrix(runif(1024L) < noise, 32L, 32L)
    img[flip] <- 1 - img[flip]
  }
  as.vector(img)
}

make_dataset <- function(n, noise = 0.03) {
  n <- max(1L, as.integer(n))
  y <- sample(rep_len(0:9, n))
  X <- matrix(
    t(vapply(
      seq_len(n),
      function(i) prep_icon(make_digit(y[i], noise = noise), denoise = TRUE),
      numeric(1024L)
    )),
    nrow = n,
    ncol = 1024L
  )
  list(X = X, y = y)
}

one_hot <- function(y) {
  Y <- matrix(0, length(y), 10L)
  Y[cbind(seq_along(y), y + 1L)] <- 1
  Y
}

init_net <- function(H1, H2, act = "relu", n_in = 1024L, n_out = 10L,
                     momentum = 0.9) {
  H1 <- max(1L, as.integer(H1))
  H2 <- max(1L, as.integer(H2))
  n_in <- as.integer(n_in)
  n_out <- as.integer(n_out)
  act <- match.arg(act, c("relu", "tanh", "sigmoid"))
  
  gain <- if (identical(act, "relu")) sqrt(2) else 1
  list(
    W1 = matrix(rnorm(n_in * H1, sd = gain / sqrt(n_in)), n_in, H1),
    b1 = rep(0, H1),
    W2 = matrix(rnorm(H1 * H2, sd = gain / sqrt(H1)), H1, H2),
    b2 = rep(0, H2),
    W3 = matrix(rnorm(H2 * n_out, sd = 1 / sqrt(H2)), H2, n_out),
    b3 = rep(0, n_out),
    vW1 = matrix(0, n_in, H1), vb1 = rep(0, H1),
    vW2 = matrix(0, H1, H2),   vb2 = rep(0, H2),
    vW3 = matrix(0, H2, n_out), vb3 = rep(0, n_out),
    H1 = H1, H2 = H2, act = act, momentum = momentum,
    batch_loss = NULL, grad_norm = NULL
  )
}

act_fun <- function(z, act) {
  switch(
    act,
    relu = pmax(z, 0),
    tanh = tanh(pmax(-20, pmin(20, z))),
    sigmoid = { z <- pmax(-30, pmin(30, z)); 1 / (1 + exp(-z)) },
    stop("Unknown activation: ", act)
  )
}

act_deriv <- function(z, a, act) {
  switch(
    act,
    relu = (z > 0) * 1,
    tanh = pmax(0, 1 - a^2),
    sigmoid = pmax(0, a * (1 - a)),
    stop("Unknown activation: ", act)
  )
}

softmax <- function(Z) {
  Z <- matrix(as.numeric(Z), nrow = nrow(Z), ncol = ncol(Z))
  Z <- Z - apply(Z, 1L, max)
  E <- exp(Z)
  E / rowSums(E)
}

forward <- function(net, X) {
  n_in <- if (!is.null(nrow(net$W1))) nrow(net$W1) else 1024L
  H1 <- max(1L, as.integer(net$H1))
  H2 <- max(1L, as.integer(net$H2))
  act <- if (is.null(net$act) || !nzchar(net$act)) "relu" else as.character(net$act)[1L]
  
  W1 <- matrix(as.numeric(net$W1), nrow = n_in, ncol = H1)
  W2 <- matrix(as.numeric(net$W2), nrow = H1, ncol = H2)
  W3 <- matrix(as.numeric(net$W3), nrow = H2, ncol = 10L)
  b1 <- as.numeric(net$b1)[seq_len(H1)]
  b2 <- as.numeric(net$b2)[seq_len(H2)]
  b3 <- as.numeric(net$b3)[seq_len(10L)]
  
  if (!is.matrix(X)) {
    X <- matrix(as.numeric(X), ncol = n_in)
  } else {
    X <- matrix(as.numeric(X), nrow = nrow(X), ncol = ncol(X))
  }
  if (ncol(X) != n_in) {
    stop(sprintf("Input has %d columns, expected %d", ncol(X), n_in))
  }
  
  n <- nrow(X)
  Z1 <- matrix(as.numeric(X %*% W1 + rep(b1, each = n)), nrow = n, ncol = H1)
  A1 <- matrix(as.numeric(act_fun(Z1, act)), nrow = n, ncol = H1)
  Z2 <- matrix(as.numeric(A1 %*% W2 + rep(b2, each = n)), nrow = n, ncol = H2)
  A2 <- matrix(as.numeric(act_fun(Z2, act)), nrow = n, ncol = H2)
  Z3 <- matrix(as.numeric(A2 %*% W3 + rep(b3, each = n)), nrow = n, ncol = 10L)
  list(Z1 = Z1, A1 = A1, Z2 = Z2, A2 = A2, P = softmax(Z3))
}

cross_entropy <- function(P, y) {
  -mean(log(P[cbind(seq_along(y), y + 1L)] + 1e-12))
}

evaluate <- function(net, X, y) {
  P <- forward(net, X)$P
  pred <- max.col(P) - 1L
  list(loss = cross_entropy(P, y), acc = mean(pred == y), pred = pred)
}

train_epoch <- function(net, X, y, lr, batch) {
  n_in <- if (!is.null(nrow(net$W1))) nrow(net$W1) else 1024L
  H1 <- max(1L, as.integer(net$H1))
  H2 <- max(1L, as.integer(net$H2))
  act <- if (is.null(net$act) || !nzchar(net$act)) "relu" else as.character(net$act)[1L]
  
  net$W1  <- matrix(as.numeric(net$W1),  nrow = n_in, ncol = H1)
  net$W2  <- matrix(as.numeric(net$W2),  nrow = H1,   ncol = H2)
  net$W3  <- matrix(as.numeric(net$W3),  nrow = H2,   ncol = 10L)
  net$vW1 <- matrix(as.numeric(net$vW1), nrow = n_in, ncol = H1)
  net$vW2 <- matrix(as.numeric(net$vW2), nrow = H1,   ncol = H2)
  net$vW3 <- matrix(as.numeric(net$vW3), nrow = H2,   ncol = 10L)
  
  if (!is.matrix(X)) X <- matrix(as.numeric(X), ncol = n_in)
  n <- nrow(X)
  Y <- one_hot(y)
  idx <- sample.int(n)
  mu <- if (is.null(net$momentum)) 0.9 else net$momentum
  batch <- max(1L, as.integer(batch))
  bl <- numeric(0)
  gn <- matrix(0, 0, 3)
  
  for (s in seq(1L, n, by = batch)) {
    b  <- idx[s:min(s + batch - 1L, n)]
    xb <- X[b, , drop = FALSE]
    yb <- Y[b, , drop = FALSE]
    m  <- length(b)
    
    f <- forward(net, xb)
    bl <- c(bl, cross_entropy(f$P, y[b]))
    
    dZ3 <- (f$P - yb) / m
    dW3 <- crossprod(f$A2, dZ3); db3 <- colSums(dZ3)
    dZ2 <- (dZ3 %*% t(net$W3)) * act_deriv(f$Z2, f$A2, act)
    dW2 <- crossprod(f$A1, dZ2); db2 <- colSums(dZ2)
    dZ1 <- (dZ2 %*% t(net$W2)) * act_deriv(f$Z1, f$A1, act)
    dW1 <- crossprod(xb, dZ1);   db1 <- colSums(dZ1)
    
    gn <- rbind(gn, c(sqrt(sum(dW1^2)), sqrt(sum(dW2^2)),
                      sqrt(sum(dW3^2))))
    
    net$vW3 <- mu * net$vW3 - lr * dW3; net$W3 <- net$W3 + net$vW3
    net$vb3 <- mu * net$vb3 - lr * db3; net$b3 <- net$b3 + net$vb3
    net$vW2 <- mu * net$vW2 - lr * dW2; net$W2 <- net$W2 + net$vW2
    net$vb2 <- mu * net$vb2 - lr * db2; net$b2 <- net$b2 + net$vb2
    net$vW1 <- mu * net$vW1 - lr * dW1; net$W1 <- net$W1 + net$vW1
    net$vb1 <- mu * net$vb1 - lr * db1; net$b1 <- net$b1 + net$vb1
  }
  
  net$batch_loss <- bl
  net$grad_norm  <- colMeans(gn)
  net
}