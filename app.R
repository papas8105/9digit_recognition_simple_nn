# =====================================================================
# app.R : interactive Shiny app (visualization, statistics, theory, maths, code)
# Deep network: 1024 -> H1 -> H2 -> 10
# =====================================================================
library(shiny)
source("nn_core.R")

pal_div  <- colorRampPalette(c("#2166AC", "white", "#B2182B"))(101)
pal_prob <- colorRampPalette(c("white", "forestgreen"))(101)

mat_img <- function(v) t(matrix(v, 32, 32))[, 32:1]

read_src <- function(f) {
  if (file.exists(f)) paste(readLines(f, warn = FALSE), collapse = "\n")
  else paste("File", f, "not found")
}

stats_theory_html <- r"---(
<h3>Why are probability distributions in this tab?</h3>
<p>Training a neural network produces noisy mini-batch losses, weight
distributions, and test predictions. Probability distributions give you
<b>reference shapes</b>, <b>critical values</b>, and <b>hypothesis tests</b>
to judge whether what you see is meaningful change or sampling noise.</p>

<h3>How each distribution relates to this app</h3>
<ul>
<li><b>Student's <i>t</i> distribution (used below)</b>: Powers the two-sample
Welch <i>t</i>-test comparing mini-batch losses in epoch 1 against the latest
epoch, as well as the confidence interval for mean mini-batch loss. Because
mini-batch counts can be modest, <i>t</i> accounts for estimating variance
from the sample; as degrees of freedom grow, it converges to the standard
normal.</li>
<li><b>Normal distribution (used below &amp; reference)</b>: Serves as the
benchmark in the normal QQ-plot and weight histograms, and acts as the
asymptotic limit of Student's <i>t</i>. Note that trained weights are not
guaranteed to stay Gaussian, so QQ-plots are diagnostic rather than a rule.</li>
<li><b>Chi-square distribution (used below)</b>: Underlies the Pearson
chi-square goodness-of-fit test on predicted test-set digit counts against a
uniform (10% each) baseline. In broader statistical theory, chi-square also
describes sample variance scaling under normality.</li>
<li><b><i>F</i> distribution (reference / conceptual)</b>: Included in the
explorer alongside <i>t</i>, normal, and chi-square so you can compare
skewed positive-support distributions and critical regions. In classical
statistics it governs variance ratios (such as ANOVA), though this app uses
Welch's <i>t</i>-test and an exact binomial test for test accuracy instead.</li>
</ul>

<h3>Reading the statistical outputs</h3>
<ul>
<li><b>p-value vs. alpha</b>: A small <i>p</i>-value (below <code>alpha</code>)
means the observed difference or imbalance would be unlikely under the null
hypothesis alone—it measures statistical evidence, not practical importance
or generalization quality by itself.</li>
<li><b>Test accuracy binomial test</b>: Checks whether overall accuracy on the
held-out test set beats random guessing (10% across 10 balanced digit classes).</li>
</ul>
)---"

theory_html <- r"---(
<h3>1. What is an artificial neural network?</h3>
<p>A neural network maps an input vector to an output by alternating
<b>linear maps</b> and <b>non-linear activations</b>. Each <i>neuron</i>
computes a weighted sum of its inputs, adds a bias and applies a non-linear
function.</p>

<h3>2. Images as vectors</h3>
<p>A 32x32 black and white icon has 1024 pixels with values 0 or 1, flattened
into a vector of length 1024. The output layer has 10 units, one per digit.</p>

<h3>3. Layers used in this app</h3>
<ul>
<li><b>Input layer</b>: 1024 pixels.</li>
<li><b>First hidden layer</b> (H1 neurons): learns stroke-like <i>templates</i>
shown in the templates plot.</li>
<li><b>Second hidden layer</b> (H2 neurons): combines those templates into
higher-level parts of a digit.</li>
<li><b>Output layer</b>: 10 neurons with <i>softmax</i>, giving a probability
distribution over the digits.</li>
</ul>
<p>Stacking two hidden layers lets the network build more abstract features
than a single layer can.</p>

<h3>4. Activation functions</h3>
<ul>
<li><b>ReLU</b>: cheap, avoids vanishing gradients, the default.</li>
<li><b>tanh</b>: smooth, centred at zero, saturates for large inputs.</li>
<li><b>sigmoid</b>: squashes to (0, 1), saturates easily.</li>
</ul>

<h3>5. Learning</h3>
<p>Training minimises the <b>cross-entropy loss</b>. <b>Back-propagation</b>
applies the chain rule from the output back through both hidden layers, and
<b>gradient descent</b> (with momentum) moves the weights against the gradient.
One pass through the training set is an <i>epoch</i>.</p>

<h3>6. Generalisation</h3>
<p>The model is tested on a held-out set it never trains on. Freehand drawings
differ from the synthetic font, so every icon is centred and rescaled before it
enters the network, keeping your drawing in the same coordinate system the model
learned.</p>

<h3>7. Hyper-parameters to explore</h3>
<ul>
<li><b>Learning rate</b>: too small is slow, too large oscillates.</li>
<li><b>Hidden units</b>: more units give more capacity.</li>
<li><b>Batch size</b>: small batches are noisy but update more often.</li>
<li><b>Noise</b>: harder data, more robust templates.</li>
</ul>

<h3>8. Limitations</h3>
<p>A fully connected network ignores the 2-D neighbourhood structure of the
image. <b>Convolutional networks</b> build in translation invariance and are
the standard tool for real handwriting.</p>
)---"

math_html <- r"---(
<h3>1. Notation</h3>
<p>Row-vector sample \(x^{\top} \in \{0,1\}^{1024}\) (batch matrix
\(X \in \mathbb{R}^{m \times 1024}\)), hidden widths \(H_1, H_2\),
classes \(K=10\). Parameters \((W_1,b_1), (W_2,b_2), (W_3,b_3)\).</p>
<p>Number of parameters:
\(1025H_1 + (H_1+1)H_2 + (H_2+1)\cdot 10\).</p>

<h3>2. Forward pass (row-wise batch convention)</h3>
$$
Z^{(1)} = X W_1 + \mathbf{1}_m b_1^{\top}, \quad A^{(1)} = \varphi(Z^{(1)})
$$
$$
Z^{(2)} = A^{(1)} W_2 + \mathbf{1}_m b_2^{\top}, \quad A^{(2)} = \varphi(Z^{(2)})
$$
$$
\hat{Y}_{i,k} = \frac{\exp\!\left((A^{(2)} W_3 + \mathbf{1}_m b_3^{\top})_{i,k}\right)}
{\sum_{j=1}^{K} \exp\!\left((A^{(2)} W_3 + \mathbf{1}_m b_3^{\top})_{i,j}\right)}
$$

<h3>3. Loss (cross-entropy)</h3>
$$
L = -\frac{1}{m}\sum_{i=1}^{m}\ln \hat{Y}_{i,\, c_i}
$$

<h3>4. Back-propagation</h3>
$$
\delta^{(3)} = \frac{1}{m}\left(\hat{Y} - Y\right)
$$
$$
\frac{\partial L}{\partial W_3} = A^{(2)\top}\delta^{(3)}, \quad
\delta^{(2)} = \left(\delta^{(3)}W_3^{\top}\right)\odot \varphi'(Z^{(2)})
$$
$$
\frac{\partial L}{\partial W_2} = A^{(1)\top}\delta^{(2)}, \quad
\delta^{(1)} = \left(\delta^{(2)}W_2^{\top}\right)\odot \varphi'(Z^{(1)})
$$
$$
\frac{\partial L}{\partial W_1} = X^{\top}\delta^{(1)}
$$

<h3>5. Update (momentum)</h3>
$$
v \leftarrow \mu v - \eta\nabla_\theta L, \qquad \theta \leftarrow \theta + v
$$

<h3>6. Accuracy</h3>
$$
\mathrm{acc} = \frac{1}{N}\sum_{i=1}^{N}\mathbb{1}\!\left[\arg\max_k \hat{Y}_{i,k} = c_i\right]
$$
)---"

pad_js <- HTML("
(function() {
  const N = 32;
  let canvas, ctx, gridCanvas, gridCtx;
  let mode = null;
  let lastCell = null;
  let hoverPen = false;

  function initPad() {
    canvas = document.getElementById('draw_canvas');
    gridCanvas = document.getElementById('grid_canvas');
    if (!canvas || !gridCanvas) return;
    ctx = canvas.getContext('2d');
    gridCtx = gridCanvas.getContext('2d');

    canvas.width = N;
    canvas.height = N;
    gridCanvas.width = 320;
    gridCanvas.height = 320;

    ctx.imageSmoothingEnabled = false;
    drawGridOverlay();
    clearCanvasVisual();

    canvas.addEventListener('contextmenu', function(e) { e.preventDefault(); });

    canvas.addEventListener('mousedown', function(e) {
      e.preventDefault();
      if (e.button === 0) mode = 'draw';
      else if (e.button === 2) mode = 'erase';
      else return;
      const pt = getCell(e.clientX, e.clientY);
      lastCell = pt;
      paintSegment(pt, pt, mode);
    });

    window.addEventListener('mousemove', function(e) {
      if (!canvas) return;
      const pt = getCell(e.clientX, e.clientY);
      const inside = pt.col >= 0 && pt.col < N && pt.row >= 0 && pt.row < N;
      if (hoverPen && inside) {
        const activeMode = (e.buttons === 2) ? 'erase' : 'draw';
        paintSegment(lastCell || pt, pt, activeMode);
        lastCell = pt;
        return;
      }
      if (!mode) return;
      if (inside) {
        paintSegment(lastCell || pt, pt, mode);
        lastCell = pt;
      } else {
        lastCell = null;
      }
    });

    function finishStroke() {
      if (mode) {
        mode = null;
        lastCell = null;
        syncToShiny();
      } else if (hoverPen) {
        lastCell = null;
        syncToShiny();
      }
    }

    window.addEventListener('mouseup', finishStroke);
    canvas.addEventListener('mouseleave', function() {
      if (hoverPen) { lastCell = null; syncToShiny(); }
    });

    canvas.addEventListener('touchstart', function(e) {
      if (e.touches.length === 0) return;
      e.preventDefault();
      mode = 'draw';
      const t = e.touches[0];
      const pt = getCell(t.clientX, t.clientY);
      lastCell = pt;
      paintSegment(pt, pt, mode);
    }, { passive: false });

    canvas.addEventListener('touchmove', function(e) {
      if (!mode || e.touches.length === 0) return;
      e.preventDefault();
      const t = e.touches[0];
      const pt = getCell(t.clientX, t.clientY);
      paintSegment(lastCell || pt, pt, mode);
      lastCell = pt;
    }, { passive: false });

    canvas.addEventListener('touchend', function() {
      if (mode) { mode = null; lastCell = null; syncToShiny(); }
    });
  }

  function drawGridOverlay() {
    gridCtx.clearRect(0, 0, 320, 320);
    gridCtx.strokeStyle = 'rgba(180, 180, 180, 0.35)';
    gridCtx.lineWidth = 1;
    const step = 320 / N;
    for (let i = 0; i <= N; i++) {
      const pos = Math.round(i * step) + 0.5;
      gridCtx.beginPath(); gridCtx.moveTo(pos, 0); gridCtx.lineTo(pos, 320); gridCtx.stroke();
      gridCtx.beginPath(); gridCtx.moveTo(0, pos); gridCtx.lineTo(320, pos); gridCtx.stroke();
    }
  }

  function getBrushRadius() {
    const el = document.querySelector('input[name=\"brush\"]:checked');
    if (!el) return 1;
    const v = parseInt(el.value, 10);
    return isNaN(v) ? 1 : Math.max(0, v);
  }

  function getCell(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const x = (clientX - rect.left) / rect.width;
    const y = (clientY - rect.top) / rect.height;
    return { col: Math.floor(x * N), row: Math.floor(y * N) };
  }

  function stampDisk(col, row, rad, color) {
    ctx.fillStyle = color;
    for (let dr = -rad; dr <= rad; dr++) {
      for (let dc = -rad; dc <= rad; dc++) {
        if (dr * dr + dc * dc <= rad * rad + 0.35) {
          const r = row + dr, c = col + dc;
          if (r >= 0 && r < N && c >= 0 && c < N) ctx.fillRect(c, r, 1, 1);
        }
      }
    }
  }

  function paintSegment(a, b, paintMode) {
    const rad = getBrushRadius();
    const color = (paintMode === 'erase') ? '#FFFFFF' : '#000000';
    const steps = Math.max(1, Math.abs(b.col - a.col), Math.abs(b.row - a.row));
    for (let i = 0; i <= steps; i++) {
      const t = i / steps;
      const c = Math.round(a.col + (b.col - a.col) * t);
      const r = Math.round(a.row + (b.row - a.row) * t);
      stampDisk(c, r, rad, color);
    }
  }

  function clearCanvasVisual() {
    if (!ctx) return;
    ctx.fillStyle = '#FFFFFF';
    ctx.fillRect(0, 0, N, N);
  }

  function syncToShiny() {
    if (!ctx || !window.Shiny) return;
    const img = ctx.getImageData(0, 0, N, N).data;
    const vec = new Array(N * N);
    for (let c = 0; c < N; c++) {
      for (let r = 0; r < N; r++) {
        const idx = (r * N + c) * 4;
        const dark = (255 - img[idx]) / 255;
        vec[c * N + r] = dark > 0.25 ? 1 : 0;
      }
    }
    Shiny.setInputValue('canvas_pixels', vec, { priority: 'event' });
  }

  Shiny.addCustomMessageHandler('set_canvas_pixels', function(vec) {
    if (!ctx || !Array.isArray(vec) || vec.length !== N * N) return;
    clearCanvasVisual();
    ctx.fillStyle = '#000000';
    for (let c = 0; c < N; c++) {
      for (let r = 0; r < N; r++) {
        if (vec[c * N + r] > 0.5) ctx.fillRect(c, r, 1, 1);
      }
    }
  });

  $(document).on('change', '#pen', function() {
    hoverPen = !!this.checked;
    lastCell = null;
  });

  $(document).on('shiny:connected', function() {
    initPad();
    syncToShiny();
  });
})();
")

pad_css <- HTML("
#pad_container {
  position: relative;
  width: 100%;
  max-width: 320px;
  aspect-ratio: 1 / 1;
  margin: 0 auto 8px auto;
  border: 1px solid #888;
  border-radius: 4px;
  overflow: hidden;
  background: #ffffff;
  user-select: none;
  -webkit-user-select: none;
}
#draw_canvas, #grid_canvas {
  position: absolute;
  top: 0;
  left: 0;
  width: 100%;
  height: 100%;
}
#draw_canvas { cursor: crosshair; z-index: 1; }
#grid_canvas { pointer-events: none; z-index: 2; }
")

ui <- navbarPage(
  "Neural network digit recognizer (32x32 black and white icons)",
  header = tags$head(tags$style(pad_css), tags$script(pad_js)),
  
  tabPanel("Visualization",
           sidebarLayout(
             sidebarPanel(width = 3,
                          h4("Network and data"),
                          sliderInput("H1", "Hidden layer 1 neurons", 4, 64, 32, step = 2),
                          sliderInput("H2", "Hidden layer 2 neurons", 4, 64, 24, step = 2),
                          selectInput("act", "Activation", c("relu", "tanh", "sigmoid")),
                          sliderInput("ntrain", "Training icons", 200, 3000, 2000, step = 100),
                          sliderInput("noise", "Pixel noise", 0, 0.2, 0.03, step = 0.01),
                          numericInput("seed", "Random seed", 1, min = 1, step = 1),
                          h4("Training"),
                          sliderInput("lr", "Learning rate", 0.005, 0.5, 0.02, step = 0.005),
                          sliderInput("batch", "Batch size", 8, 128, 32, step = 8),
                          sliderInput("maxep", "Max epochs", 10, 400, 150, step = 10),
                          sliderInput("speed", "Animation delay (ms)", 50, 1000, 150, step = 50),
                          actionButton("run", "Start training", class = "btn-primary"),
                          actionButton("step", "1 epoch"),
                          actionButton("reset", "Reset"),
                          hr(),
                          verbatimTextOutput("status")
             ),
             mainPanel(width = 9,
                       fluidRow(
                         column(6, h4("Learning curves"), plotOutput("curves", height = "280px")),
                         column(6, h4("Layer-1 templates (columns of W1)"),
                                plotOutput("weights", height = "280px"))
                       ),
                       fluidRow(
                         column(12, h4("Training icons (first 20)"),
                                plotOutput("samples", height = "130px"))
                       ),
                       hr(),
                       h4("Live training dynamics"),
                       fluidRow(
                         column(6, plotOutput("dyn_grad", height = "260px")),
                         column(6, plotOutput("dyn_w", height = "260px"))
                       ),
                       fluidRow(
                         column(6, plotOutput("dyn_act", height = "320px")),
                         column(6, plotOutput("dyn_conf", height = "320px"))
                       ),
                       hr(),
                       h4("Draw a digit and watch the forward pass"),
                       fluidRow(
                         column(4,
                                wellPanel(
                                  tags$div(id = "pad_container",
                                           tags$canvas(id = "draw_canvas"),
                                           tags$canvas(id = "grid_canvas")
                                  ),
                                  helpText(
                                    strong("Custom training:"),
                                    "Draw a digit, pick its label under ", strong("Digit"),
                                    ", and click ", strong("Add my drawing to training set"),
                                    " before training."
                                  ),
                                  fluidRow(
                                    column(6, radioButtons("brush", "Brush radius",
                                                           c("Fine" = 0, "Medium" = 1, "Thick" = 2),
                                                           selected = 1, inline = TRUE)),
                                    column(6, checkboxInput("pen", "Hover to draw", FALSE))
                                  ),
                                  fluidRow(
                                    column(4, actionButton("clear", "Clear", width = "100%")),
                                    column(4, selectInput("digit", "Digit", 0:9, width = "100%")),
                                    column(4, actionButton("load", "Load", width = "100%"))
                                  ),
                                  tags$div(style = "margin-top: 8px;",
                                           actionButton("add_train", "Add my drawing to training set",
                                                        width = "100%", class = "btn-info")
                                  ),
                                  h4("What the network sees (normalised)"),
                                  plotOutput("preview", height = "120px")
                                )
                         ),
                         column(4, wellPanel(
                           h3(textOutput("pred")),
                           plotOutput("probs", height = "300px"),
                           actionButton("fp", "Animate forward pass", width = "100%")
                         )),
                         column(4, wellPanel(plotOutput("netplot", height = "470px")))
                       )
             )
           )
  ),
  
  tabPanel("Statistics",
           sidebarLayout(
             sidebarPanel(width = 3,
                          selectInput("dist", "Distribution",
                                      c("Student t", "Normal", "Chi-square", "F")),
                          sliderInput("df1", "Degrees of freedom (nu / df1)", 1, 100, 5),
                          sliderInput("df2", "df2 (F only)", 1, 100, 20),
                          sliderInput("alpha", "Significance level alpha", 0.001, 0.2, 0.05,
                                      step = 0.001),
                          checkboxInput("overlay", "Overlay normal and other nu (Student t)", TRUE)
             ),
             mainPanel(width = 9,
                       h4("Distribution explorer"),
                       fluidRow(
                         column(6, plotOutput("dist_pdf", height = "280px")),
                         column(6, plotOutput("dist_cdf", height = "280px"))
                       ),
                       verbatimTextOutput("dist_txt"),
                       hr(),
                       h4("Student t applied to the network (train for at least 2 epochs)"),
                       fluidRow(
                         column(6, plotOutput("t_loss", height = "280px")),
                         column(6, plotOutput("t_dens", height = "280px"))
                       ),
                       verbatimTextOutput("t_txt"),
                       hr(),
                       fluidRow(
                         column(6, plotOutput("qq", height = "280px")),
                         column(6, plotOutput("chi_plot", height = "280px"))
                       ),
                       verbatimTextOutput("chi_txt"),
                       hr(),
                       HTML(stats_theory_html)
             )
           )
  ),
  
  tabPanel("Theory", fluidPage(column(8, offset = 2, HTML(theory_html)))),
  tabPanel("Mathematics",
           fluidPage(column(8, offset = 2, withMathJax(HTML(math_html))))),
  tabPanel("Code",
           fluidPage(
             h3("nn_core.R"), verbatimTextOutput("code_core"),
             h3("app.R"), verbatimTextOutput("code_app")
           )
  )
)

server <- function(input, output, session) {
  
  rv <- reactiveValues(
    net = NULL, hist = NULL, epoch = 0, running = FALSE,
    stage = 3, animating = FALSE, custom_count = 0L,
    Xtr = NULL, ytr = NULL, Xte = NULL, yte = NULL,
    gh = NULL, bl_first = NULL, bl_last = NULL
  )
  pad <- reactiveVal(rep(0, 1024))
  
  test_eval <- reactive({
    req(rv$net, rv$Xte, rv$yte)
    evaluate(rv$net, rv$Xte, rv$yte)
  })
  
  add_hist <- function() {
    req(rv$net, rv$Xtr, rv$ytr, rv$Xte, rv$yte)
    tr <- evaluate(rv$net, rv$Xtr, rv$ytr)
    te <- test_eval()
    rv$hist <- rbind(rv$hist,
                     data.frame(epoch = rv$epoch, loss_tr = tr$loss, loss_te = te$loss,
                                acc_tr = tr$acc, acc_te = te$acc))
  }
  
  do_reset <- function() {
    req(input$H1, input$H2, input$act, input$ntrain,
        !is.na(input$noise), !is.na(input$seed))
    set.seed(as.integer(input$seed))
    tr <- make_dataset(input$ntrain, input$noise)
    te <- make_dataset(300, input$noise)
    rv$Xtr <- tr$X; rv$ytr <- tr$y
    rv$Xte <- te$X; rv$yte <- te$y
    rv$net <- init_net(input$H1, input$H2, input$act)
    rv$hist <- NULL; rv$epoch <- 0; rv$running <- FALSE
    rv$custom_count <- 0L
    rv$gh <- NULL; rv$bl_first <- NULL; rv$bl_last <- NULL
    add_hist()
    updateActionButton(session, "run", label = "Start training")
  }
  
  do_epoch <- function() {
    req(rv$net, rv$Xtr, rv$ytr, input$lr, input$batch)
    rv$net <- train_epoch(rv$net, rv$Xtr, rv$ytr, input$lr, input$batch)
    rv$epoch <- rv$epoch + 1
    n <- rv$net
    rv$gh <- rbind(rv$gh, data.frame(
      epoch = rv$epoch,
      g1 = max(n$grad_norm[1], 1e-12),
      g2 = max(n$grad_norm[2], 1e-12),
      g3 = max(n$grad_norm[3], 1e-12),
      w1 = sqrt(sum(n$W1^2)), w2 = sqrt(sum(n$W2^2)), w3 = sqrt(sum(n$W3^2))
    ))
    if (is.null(rv$bl_first)) rv$bl_first <- n$batch_loss
    rv$bl_last <- n$batch_loss
    add_hist()
  }
  
  observeEvent(list(input$reset, input$H1, input$H2, input$act, input$ntrain,
                    input$noise, input$seed), do_reset(), ignoreNULL = FALSE)
  
  observeEvent(input$run, {
    rv$running <- !rv$running
    updateActionButton(session, "run",
                       label = if (rv$running) "Pause" else "Start training")
  })
  
  observeEvent(input$step, {
    rv$running <- FALSE
    updateActionButton(session, "run", label = "Start training")
    do_epoch()
  })
  
  observe({
    req(rv$running)
    invalidateLater(input$speed, session)
    isolate({
      if (rv$epoch >= input$maxep) {
        rv$running <- FALSE
        updateActionButton(session, "run", label = "Start training")
      } else do_epoch()
    })
  })
  
  tm <- reactiveTimer(800)
  observe({
    tm()
    isolate({
      if (rv$animating) {
        rv$stage <- rv$stage + 1
        if (rv$stage >= 3) rv$animating <- FALSE
      }
    })
  })
  observeEvent(input$fp, { rv$stage <- 0; rv$animating <- TRUE })
  
  observeEvent(input$canvas_pixels, {
    px <- suppressWarnings(as.numeric(input$canvas_pixels))
    if (length(px) == 1024L && !any(is.na(px))) {
      pad(pmax(0, pmin(1, px)))
      rv$stage <- 3L
    }
  }, ignoreNULL = TRUE)
  
  observeEvent(input$clear, {
    z <- rep(0, 1024)
    pad(z)
    session$sendCustomMessage("set_canvas_pixels", z)
  })
  
  observeEvent(input$load, {
    d_img <- make_digit(as.numeric(input$digit), input$noise)
    pad(d_img)
    session$sendCustomMessage("set_canvas_pixels", d_img)
  })
  
  observeEvent(input$add_train, {
    req(rv$Xtr, rv$ytr)
    if (sum(pad()) == 0) {
      showNotification("Draw a digit first before adding it.", type = "warning")
      return()
    }
    lbl <- as.integer(input$digit)
    norm_vec <- prep_icon(pad(), denoise = TRUE)
    rv$Xtr <- rbind(matrix(rep(norm_vec, each = 10L), nrow = 10L), rv$Xtr)
    rv$ytr <- c(rep(lbl, 10L), rv$ytr)
    rv$custom_count <- rv$custom_count + 1L
    showNotification(
      sprintf("Added custom digit '%d' (x10 copies) to training set (total custom: %d).",
              lbl, rv$custom_count),
      type = "message")
  })
  
  fwd <- reactive({
    req(rv$net)
    forward(rv$net, matrix(prep_icon(pad(), denoise = TRUE), nrow = 1L, ncol = 1024L))
  })
  
  output$status <- renderText({
    req(rv$hist)
    h <- tail(rv$hist, 1)
    sprintf(paste(
      "Epoch: %d / %d\nTrain loss: %.4f\nTrain acc:  %.1f %%",
      "\nTest acc:   %.1f %%\nCustom digits: %d"),
      rv$epoch, input$maxep, h$loss_tr, 100 * h$acc_tr,
      100 * h$acc_te, rv$custom_count)
  })
  
  output$curves <- renderPlot({
    req(rv$hist)
    h <- rv$hist
    par(mfrow = c(1, 2), mar = c(4, 4, 2, 1))
    plot(h$epoch, h$loss_tr, type = "b", pch = 16, cex = 0.5,
         col = "firebrick", xlim = c(0, input$maxep),
         ylim = range(c(0, h$loss_tr, h$loss_te)),
         xlab = "Epoch", ylab = "Cross-entropy loss", main = "Loss")
    lines(h$epoch, h$loss_te, col = "steelblue", lwd = 2)
    legend("topright", c("train", "test"),
           col = c("firebrick", "steelblue"), lty = 1, bty = "n", cex = 0.8)
    plot(h$epoch, h$acc_tr, type = "b", pch = 16, cex = 0.5,
         col = "firebrick", xlim = c(0, input$maxep), ylim = c(0, 1),
         xlab = "Epoch", ylab = "Accuracy", main = "Accuracy")
    lines(h$epoch, h$acc_te, col = "steelblue", lwd = 2)
    abline(h = 0.1, lty = 3, col = "grey50")
  })
  
  output$weights <- renderPlot({
    req(rv$net)
    net <- rv$net; H <- net$H1
    nc <- ceiling(sqrt(H)); nr <- ceiling(H / nc)
    par(mfrow = c(nr, nc), mar = c(0.2, 0.2, 0.2, 0.2), oma = c(0, 0, 0, 0))
    m <- max(abs(net$W1)) + 1e-9
    for (j in 1:H) {
      image(1:32, 1:32, mat_img(net$W1[, j]), col = pal_div,
            zlim = c(-m, m), axes = FALSE)
      box(col = "grey80")
    }
  })
  
  output$samples <- renderPlot({
    req(rv$Xtr, rv$ytr)
    par(mfrow = c(2, 10), mar = c(0, 0, 1.2, 0))
    for (i in 1:20) {
      image(1:32, 1:32, mat_img(rv$Xtr[i, ]), col = c("white", "black"),
            axes = FALSE, main = rv$ytr[i], cex.main = 0.9)
      box(col = "grey70")
    }
  })
  
  output$preview <- renderPlot({
    par(mar = c(0, 0, 0, 0))
    image(1:32, 1:32, mat_img(prep_icon(pad(), denoise = TRUE)),
          col = c("white", "steelblue"), zlim = c(0, 1), axes = FALSE)
    box(col = "grey70")
  })
  
  output$pred <- renderText({
    if (sum(pad()) == 0) return("Draw or load a digit")
    p <- as.vector(fwd()$P[1, , drop = FALSE])
    sprintf("Prediction: %d  (%.1f%%)", which.max(p) - 1, 100 * max(p))
  })
  
  output$probs <- renderPlot({
    p <- if (sum(pad()) == 0) rep(0.1, 10) else as.vector(fwd()$P[1, , drop = FALSE])
    par(mar = c(4, 4, 1, 1))
    barplot(p, names.arg = 0:9, ylim = c(0, 1), xlab = "Digit",
            ylab = "Probability",
            col = if (sum(pad()) == 0) rep("grey85", 10)
            else ifelse(seq_along(p) == which.max(p), "forestgreen", "grey70"))
  })
  
  output$dyn_grad <- renderPlot({
    g <- rv$gh; req(g)
    par(mar = c(4, 4, 2, 1))
    cols <- c("firebrick", "darkorange", "steelblue")
    matplot(g$epoch, g[, c("g1", "g2", "g3")], type = "l", lty = 1, lwd = 2,
            col = cols, log = "y", xlab = "Epoch",
            ylab = "Mean gradient norm", main = "Gradient flow per layer")
    legend("topright", c("W1", "W2", "W3"), col = cols, lty = 1,
           bty = "n", cex = 0.8)
  })
  
  output$dyn_w <- renderPlot({
    req(rv$net, rv$epoch >= 0)
    net <- rv$net
    par(mfrow = c(1, 3), mar = c(4, 3, 3, 1))
    for (k in 1:3) {
      w <- as.vector(net[[paste0("W", k)]])
      s <- sd(w)
      hist(w, breaks = 30, freq = FALSE, col = "grey80", border = "white",
           main = paste0("W", k, "  (sd=", signif(s, 2), ")"), xlab = "weight")
      if (is.finite(s) && s > 0) {
        curve(dnorm(x, mean(w), s), add = TRUE, col = "firebrick", lwd = 2)
      }
    }
  })
  
  output$dyn_act <- renderPlot({
    req(rv$net, rv$Xte, rv$yte)
    f <- forward(rv$net, rv$Xte)
    M <- sapply(0:9, function(k) colMeans(f$A2[rv$yte == k, , drop = FALSE]))
    m <- max(abs(M)) + 1e-9
    par(mar = c(4, 4, 2, 1))
    image(1:10, 1:rv$net$H2, t(M), col = pal_div, zlim = c(-m, m),
          axes = FALSE, xlab = "Digit class", ylab = "H2 neuron",
          main = "Mean H2 activation per class")
    axis(1, 1:10, 0:9); axis(2)
  })
  
  output$dyn_conf <- renderPlot({
    ev <- test_eval()
    M <- as.matrix(table(factor(rv$yte, 0:9), factor(ev$pred, 0:9)))
    par(mar = c(4, 4, 2, 1))
    image(0:9, 0:9, t(M), col = pal_prob, ylim = c(9.5, -0.5), axes = FALSE,
          xlab = "Predicted", ylab = "True",
          main = sprintf("Test confusion matrix (acc %.1f%%)", 100 * ev$acc))
    axis(1, 0:9); axis(2, 0:9, las = 1)
    g <- expand.grid(p = 0:9, t = 0:9)
    text(g$p, g$t, M[cbind(g$t + 1, g$p + 1)], cex = 0.7)
  })
  
  output$netplot <- renderPlot({
    req(rv$net)
    net <- rv$net; st <- rv$stage
    H1 <- net$H1; H2 <- net$H2
    is_blank <- sum(pad()) == 0
    f <- fwd()
    a1 <- as.vector(f$A1[1, , drop = FALSE])
    a2 <- as.vector(f$A2[1, , drop = FALSE])
    p  <- as.vector(f$P[1, , drop = FALSE])
    xh1 <- 3.9; xh2 <- 6.3; xout <- 8.7
    yh1 <- seq(9.5, 0.5, length.out = H1)
    yh2 <- seq(9.5, 0.5, length.out = H2)
    yo  <- seq(9.5, 0.5, length.out = 10)
    par(mar = c(0.5, 0.5, 2.5, 0.5))
    plot(NULL, xlim = c(0, 10), ylim = c(0, 10.6), axes = FALSE,
         xlab = "", ylab = "",
         main = "Forward pass: input -> H1 -> H2 -> output", cex.main = 0.9)
    text(c(1.3, xh1, xh2, xout), 10.2, c("In", "H1", "H2", "Out"),
         cex = 0.8, font = 2)
    mini <- t(mat_img(1 - prep_icon(pad(), denoise = TRUE)))[32:1, ]
    rasterImage(as.raster(mini), 0.1, 3.9, 2.4, 6.1, interpolate = FALSE)
    rect(0.1, 3.9, 2.4, 6.1, border = "grey40")
    if (!is_blank && st >= 1)
      segments(2.4, 5, xh1, yh1, col = rgb(0.5, 0.5, 0.5, 0.18))
    if (!is_blank && st >= 2) {
      g <- expand.grid(i = 1:H1, j = 1:H2)
      cw <- a1[g$i] * net$W2[cbind(g$i, g$j)]
      al <- pmin(1, abs(cw) / (max(abs(cw)) + 1e-9))^0.7 * 0.7
      segments(xh1, yh1[g$i], xh2, yh2[g$j],
               col = rgb(ifelse(cw > 0, 0.8, 0.1), 0.2,
                         ifelse(cw > 0, 0.1, 0.8), alpha = al), lwd = 1)
    }
    if (!is_blank && st >= 3) {
      g <- expand.grid(i = 1:H2, j = 1:10)
      cw <- a2[g$i] * net$W3[cbind(g$i, g$j)]
      al <- pmin(1, abs(cw) / (max(abs(cw)) + 1e-9))^0.7 * 0.9
      segments(xh2, yh2[g$i], xout, yo[g$j],
               col = rgb(ifelse(cw > 0, 0.8, 0.1), 0.2,
                         ifelse(cw > 0, 0.1, 0.8), alpha = al), lwd = 1.3)
    }
    colr <- function(v) {
      idx <- pmax(1, pmin(101, round((v / (max(abs(v)) + 1e-9) + 1) / 2 * 100) + 1))
      pal_div[idx]
    }
    points(rep(xh1, H1), yh1, pch = 21, cex = if (H1 > 24) 1.2 else 1.9,
           bg = if (!is_blank && st >= 1) colr(a1) else "white")
    points(rep(xh2, H2), yh2, pch = 21, cex = if (H2 > 24) 1.2 else 1.9,
           bg = if (!is_blank && st >= 2) colr(a2) else "white")
    points(rep(xout, 10), yo, pch = 21, cex = 2.3,
           bg = if (!is_blank && st >= 3) pal_prob[round(p * 100) + 1] else "white")
    text(xout + 0.55, yo, 0:9, adj = 0, cex = 0.85)
  })
  
  shade <- function(xs, f, col = rgb(0.7, 0.1, 0.1, 0.4)) {
    if (length(xs) > 1) {
      polygon(c(xs[1], xs, xs[length(xs)]), c(0, f(xs), 0),
              col = col, border = NA)
    }
  }
  
  dd <- reactive({
    d <- input$df1; d2 <- input$df2; a <- input$alpha
    switch(input$dist,
           "Student t" = list(
             lab = sprintf("t(nu=%d)", d), x = seq(-6, 6, length.out = 600),
             f = function(x) dt(x, d), p = function(x) pt(x, d),
             lo = qt(a / 2, d), hi = qt(1 - a / 2, d),
             mean = if (d > 1) 0 else NA,
             var = if (d > 2) d / (d - 2) else if (d > 1) Inf else NA),
           "Normal" = list(
             lab = "N(0,1)", x = seq(-6, 6, length.out = 600),
             f = dnorm, p = pnorm, lo = qnorm(a / 2), hi = qnorm(1 - a / 2),
             mean = 0, var = 1),
           "Chi-square" = list(
             lab = sprintf("chi2(%d)", d),
             x = seq(0.01, max(qchisq(0.999, d), 5), length.out = 600),
             f = function(x) dchisq(x, d), p = function(x) pchisq(x, d),
             lo = NA, hi = qchisq(1 - a, d), mean = d, var = 2 * d),
           "F" = list(
             lab = sprintf("F(%d,%d)", d, d2),
             x = seq(0.01, max(min(qf(0.99, d, d2), 10), 1), length.out = 600),
             f = function(x) df(x, d, d2), p = function(x) pf(x, d, d2),
             lo = NA, hi = qf(1 - a, d, d2),
             mean = if (d2 > 2) d2 / (d2 - 2) else NA,
             var = if (d2 > 4)
               2 * d2^2 * (d + d2 - 2) / (d * (d2 - 2)^2 * (d2 - 4)) else NA)
    )
  })
  
  output$dist_pdf <- renderPlot({
    s <- dd(); x <- s$x; y <- s$f(x)
    par(mar = c(4, 4, 2, 1))
    plot(x, y, type = "n", xlab = "x", ylab = "density",
         ylim = c(0, max(y[is.finite(y)]) * 1.1),
         main = paste("PDF:", s$lab))
    if (!is.na(s$lo) && is.finite(s$lo)) shade(x[x <= s$lo], s$f)
    if (!is.na(s$hi) && is.finite(s$hi)) shade(x[x >= s$hi], s$f)
    if (input$overlay && input$dist == "Student t") {
      for (nu in c(1, 3, 10, 30)) lines(x, dt(x, nu), col = "grey70")
      lines(x, dnorm(x), lty = 2, lwd = 2, col = "grey30")
      legend("topright", c("normal", "other nu"), lty = c(2, 1),
             col = c("grey30", "grey70"), bty = "n", cex = 0.8)
    }
    lines(x, y, lwd = 2, col = "steelblue")
    crit <- c(s$lo, s$hi); crit <- crit[!is.na(crit) & is.finite(crit)]
    if (length(crit)) abline(v = crit, lty = 3)
  })
  
  output$dist_cdf <- renderPlot({
    s <- dd(); x <- s$x
    crit <- c(s$lo, s$hi)
    crit <- crit[!is.na(crit) & is.finite(crit)]
    par(mar = c(4, 4, 2, 1))
    plot(x, s$p(x), type = "l", lwd = 2, col = "steelblue",
         xlab = "x", ylab = "P(X <= x)", main = paste("CDF:", s$lab))
    if (length(crit)) abline(v = crit, h = s$p(crit), lty = 3,
                             col = "firebrick")
  })
  
  output$dist_txt <- renderPrint({
    s <- dd()
    crit <- c(s$lo, s$hi)
    crit <- crit[!is.na(crit) & is.finite(crit)]
    cat(sprintf("%s | critical value(s): %s | mean = %s | variance = %s\n\n",
                s$lab,
                paste(signif(crit, 4), collapse = ", "),
                format(s$mean), format(s$var)))
    nu <- c(1, 2, 5, 10, 30, 100, Inf)
    cat("Two-sided critical values: Student t vs normal\n")
    print(data.frame(
      nu = nu,
      t_crit = round(qt(1 - input$alpha / 2, nu), 3),
      z_crit = round(qnorm(1 - input$alpha / 2), 3)
    ), row.names = FALSE)
  })
  
  tt <- reactive({
    req(rv$bl_first, rv$bl_last, rv$epoch >= 2,
        length(rv$bl_first) > 1L, length(rv$bl_last) > 1L)
    t.test(rv$bl_first, rv$bl_last, conf.level = 1 - input$alpha)
  })
  
  output$t_loss <- renderPlot({
    req(rv$bl_first, rv$bl_last, rv$epoch >= 2)
    par(mar = c(4, 4, 2, 1))
    dat <- list("epoch 1" = rv$bl_first,
                latest = rv$bl_last)
    boxplot(dat, names = c("epoch 1", paste("epoch", rv$epoch)),
            col = c("grey85", "lightblue"), ylab = "Mini-batch loss",
            main = "Mini-batch losses compared")
    stripchart(dat, vertical = TRUE, add = TRUE, method = "jitter",
               pch = 16, cex = 0.5, col = rgb(0, 0, 0, 0.4))
  })
  
  output$t_dens <- renderPlot({
    tr <- tt()
    nu <- unname(tr$parameter); ts <- unname(tr$statistic)
    req(is.finite(nu), nu > 0, is.finite(ts))
    lim <- max(6, abs(ts) * 1.2); x <- seq(-lim, lim, length.out = 800)
    par(mar = c(4, 4, 3, 1))
    plot(x, dt(x, nu), type = "l", lwd = 2, col = "steelblue",
         xlab = "t", ylab = "density",
         main = sprintf("Welch t = %.2f, df = %.1f, p = %.3g",
                        ts, nu, tr$p.value))
    shade(x[x >= abs(ts)], function(z) dt(z, nu))
    shade(x[x <= -abs(ts)], function(z) dt(z, nu))
    abline(v = ts, col = "firebrick", lwd = 2)
  })
  
  output$t_txt <- renderPrint({
    req(rv$epoch >= 2, rv$net, rv$Xte)
    if (length(rv$bl_first) <= 1L || length(rv$bl_last) <= 1L) {
      cat("Need at least 2 mini-batches per epoch for Welch t-test (increase training set or reduce batch size).\n")
    } else {
      tr <- tt(); print(tr)
    }
    if (length(rv$bl_last) > 1L && sd(rv$bl_last) > 0) {
      ci <- t.test(rv$bl_last, conf.level = 1 - input$alpha)$conf.int
      cat(sprintf(
        "\n%.1f%% t-interval for mean mini-batch loss (latest epoch): [%.4f, %.4f]\n",
        100 * (1 - input$alpha), ci[1], ci[2]))
    }
    ev <- test_eval()
    n <- length(rv$yte); k <- round(ev$acc * n)
    bt <- binom.test(k, n, p = 0.1, alternative = "greater",
                     conf.level = 1 - input$alpha)
    cat(sprintf(
      "Test accuracy %d/%d = %.1f%%, exact CI [%.3f, %.3f], p vs chance (10%%) = %.3g\n",
      k, n, 100 * k / n, bt$conf.int[1], bt$conf.int[2], bt$p.value))
  })
  
  output$qq <- renderPlot({
    req(rv$net)
    w <- as.vector(rv$net$W1)
    w <- w[round(seq(1, length(w), length.out = min(2000, length(w))))]
    par(mar = c(4, 4, 3, 1))
    qqnorm(w, pch = 16, cex = 0.4, main = "Normal QQ-plot of W1 weights")
    qqline(w, col = "firebrick", lwd = 2)
  })
  
  output$chi_plot <- renderPlot({
    pred <- test_eval()$pred
    cnt <- table(factor(pred, 0:9))
    par(mar = c(4, 4, 3, 1))
    barplot(cnt, col = "lightblue", xlab = "Predicted digit", ylab = "Count",
            main = "Predicted class counts vs uniform")
    abline(h = length(pred) / 10, lty = 2, col = "firebrick", lwd = 2)
  })
  
  output$chi_txt <- renderPrint({
    pred <- test_eval()$pred
    tbl <- table(factor(pred, 0:9))
    print(chisq.test(tbl, p = rep(0.1, 10),
                     simulate.p.value = any((length(pred) * 0.1) < 5)))
  })
  
  output$code_core <- renderText(read_src("nn_core.R"))
  output$code_app  <- renderText(read_src("app.R"))
}

shinyApp(ui, server)