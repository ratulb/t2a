---
layout: default
title: From Tokens to Agents
---

An evolving guide to modern AI systems: how text becomes tokens, how tokens become Transformers, and how Transformers became agents.

The goal is the narrative that connects the pieces. Each idea exists because the previous one hit a wall.

---

## 1. The Big Picture

Think of it as a stack:

**Tokenization → Sequence models → Attention / Transformers → Agents → Ops**

Diffusion sits beside the stack as a different generative paradigm.

Every layer is a response to a limitation in the one before it. Keep asking *why this step happened*.

### At a glance

| Layer | Picture it as | Core point |
|---|---|---|
| Sequences (RNN / LSTM) | Unrolled chain: x1 → h1 → x2 → h2 ... | Sequential means slow, and long context is forgotten |
| Tokenization | `unbelievable` → `["un", "believ", "able"]` → IDs | The model sees IDs, not text. Subwords balance vocabulary size and unseen words |
| Transformer | Multi-Head Attention → Add & Norm → Feed Forward | Attention replaced recurrence, unlocking parallelism and scale |
| Diffusion | Noisy image → neural net → clean image | Predicts the noise to remove, not the next token |
| The agentic shift | Goal → LLM (reason) → tool call → observation → ... → answer | From describing the world to acting on it |
| Agent architecture | Three pillars: Planning, Memory, Tools | An agent is only as good as its tools and memory |
| Operational stack | Staircase: DevOps → MLOps → LLMOps → AgentOps | Each layer contains more uncertainty than the last |
| Where it is heading | Stack diagram | More autonomy, less manual prompting. Longer context supports memory, better reasoning supports planning |

---

## 2. Sequence Models: RNN and LSTM

### Where this fits

This is where the story starts.

Language is a **sequence**. Order matters ("dog bites man" is not "man bites dog"). Length varies. A model has to read inputs of any length using a fixed set of weights.

The first serious answer was **recurrence**: read one token at a time and carry a summary forward. It worked well enough to power the first generation of neural translation and speech systems.

Its failures are the reason everything in §4 and §5 exists. Read this section as a list of problems, because attention is the answer to each.

Each token arrives as a vector. §3 explains how text becomes those vectors.

### The idea: a running summary

An RNN keeps a **hidden state** *h*: a vector of fixed size. It is the model's memory. At every step it reads the new token *x* and rewrites the state:

```
h(t) = tanh( W_x · x(t) + W_h · h(t-1) + b )
```

Think of reading a book one word at a time with a notepad of fixed size. After each word you rewrite the notepad. You never get to look back at the book.

<div class="fig"><svg viewBox="0 0 780 300" role="img" aria-label="An RNN unrolled over four time steps"><defs><marker id="f21a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f21r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><line x1="20" y1="155" x2="98" y2="155" class="d-acc" marker-end="url(#f21r)"/><text x="36" y="146" text-anchor="middle" class="d-ts">h0 = 0</text><rect x="100" y="130" width="100" height="50" rx="8" class="d-hi"/><text x="150.0" y="160.0" text-anchor="middle" class="d-t">RNN cell</text><line x1="150" y1="222" x2="150" y2="182" class="d-line" marker-end="url(#f21a)"/><rect x="115" y="224" width="70" height="30" rx="8" class="d-box"/><text x="150.0" y="244.0" text-anchor="middle" class="d-t">The</text><text x="150" y="271" text-anchor="middle" class="d-ts">x1</text><line x1="150" y1="128" x2="150" y2="86" class="d-line" marker-end="url(#f21a)"/><rect x="125" y="54" width="50" height="30" rx="8" class="d-box"/><text x="150.0" y="74.0" text-anchor="middle" class="d-t">y1</text><line x1="202" y1="155" x2="278" y2="155" class="d-acc" marker-end="url(#f21r)"/><text x="240" y="146" text-anchor="middle" class="d-t">h1</text><rect x="280" y="130" width="100" height="50" rx="8" class="d-hi"/><text x="330.0" y="160.0" text-anchor="middle" class="d-t">RNN cell</text><line x1="330" y1="222" x2="330" y2="182" class="d-line" marker-end="url(#f21a)"/><rect x="295" y="224" width="70" height="30" rx="8" class="d-box"/><text x="330.0" y="244.0" text-anchor="middle" class="d-t">cat</text><text x="330" y="271" text-anchor="middle" class="d-ts">x2</text><line x1="330" y1="128" x2="330" y2="86" class="d-line" marker-end="url(#f21a)"/><rect x="305" y="54" width="50" height="30" rx="8" class="d-box"/><text x="330.0" y="74.0" text-anchor="middle" class="d-t">y2</text><line x1="382" y1="155" x2="458" y2="155" class="d-acc" marker-end="url(#f21r)"/><text x="420" y="146" text-anchor="middle" class="d-t">h2</text><rect x="460" y="130" width="100" height="50" rx="8" class="d-hi"/><text x="510.0" y="160.0" text-anchor="middle" class="d-t">RNN cell</text><line x1="510" y1="222" x2="510" y2="182" class="d-line" marker-end="url(#f21a)"/><rect x="475" y="224" width="70" height="30" rx="8" class="d-box"/><text x="510.0" y="244.0" text-anchor="middle" class="d-t">sat</text><text x="510" y="271" text-anchor="middle" class="d-ts">x3</text><line x1="510" y1="128" x2="510" y2="86" class="d-line" marker-end="url(#f21a)"/><rect x="485" y="54" width="50" height="30" rx="8" class="d-box"/><text x="510.0" y="74.0" text-anchor="middle" class="d-t">y3</text><line x1="562" y1="155" x2="638" y2="155" class="d-acc" marker-end="url(#f21r)"/><text x="600" y="146" text-anchor="middle" class="d-t">h3</text><rect x="640" y="130" width="100" height="50" rx="8" class="d-hi"/><text x="690.0" y="160.0" text-anchor="middle" class="d-t">RNN cell</text><line x1="690" y1="222" x2="690" y2="182" class="d-line" marker-end="url(#f21a)"/><rect x="655" y="224" width="70" height="30" rx="8" class="d-box"/><text x="690.0" y="244.0" text-anchor="middle" class="d-t">down</text><text x="690" y="271" text-anchor="middle" class="d-ts">x4</text><line x1="690" y1="128" x2="690" y2="86" class="d-line" marker-end="url(#f21a)"/><rect x="665" y="54" width="50" height="30" rx="8" class="d-box"/><text x="690.0" y="74.0" text-anchor="middle" class="d-t">y4</text><line x1="742" y1="155" x2="774" y2="155" class="d-acc" marker-end="url(#f21r)"/><text x="758" y="146" text-anchor="middle" class="d-t">h4</text><text x="390" y="292" text-anchor="middle" class="d-ts">The same cell, with the same weights, is reused at every step. The accent arrows carry the memory.</text></svg><div class="figcap">Figure 2.1: An RNN unrolled over four steps. One cell, reused. The hidden state is the only thing passed forward.</div></div>

Two properties define an RNN:

* **Shared weights.** The same `W_x` and `W_h` are used at every step. That is how one set of weights handles any length.
* **State is the only memory.** Whatever the next step needs must fit inside *h*.

For language modeling, the model reads tokens 1 to *t* and predicts token *t+1*. This is the same objective that §5 uses.

### A worked example: a tiny RNN forgets

Use the smallest possible RNN: one number as state, with `h(t) = tanh(1.0 · x(t) + 0.5 · h(t-1))`.

Feed it a strong signal at step 1, then nothing:

| Step | Input x | State h |
|---|---|---|
| 1 | 2 | 0.9640 |
| 2 | 0 | 0.4479 |
| 3 | 0 | 0.2203 |
| 4 | 0 | 0.1097 |
| 5 | 0 | 0.0548 |

The signal from step 1 is nearly gone by step 5. Nothing decided to forget. The arithmetic did: each step multiplies the old state by about one half, then squashes it.

Now the same thing in reverse. When the model learns, the error signal must travel *back* from step 5 to step 1. Each step it crosses multiplies it by `W_h × (1 - h²)`. Here those four factors are 0.400, 0.476, 0.494 and 0.498. Their product is **0.047**. The gradient reaching step 1 is under 5% of its original size.

### Training and the vanishing gradient

RNNs are trained by **backpropagation through time (BPTT)**. Unroll the loop across the sequence (Figure 2.1), and you get a very deep network in which every layer shares the same weights. Then run ordinary backpropagation through it.

The gradient from step *t* back to step *t-k* is a product of *k* factors. If they are typically below 1, the product shrinks. If above 1, it grows.

<div class="fig"><svg viewBox="0 0 830 345" role="img" aria-label="Repeated multiplication by 0.9, 1.0 and 1.1 over 100 steps on a log scale"><line x1="100" y1="265.0" x2="610" y2="265.0" class="d-axis"/><text x="90" y="269.0" text-anchor="end" class="d-ts">10⁻⁴</text><line x1="100" y1="215.0" x2="610" y2="215.0" class="d-axis"/><text x="90" y="219.0" text-anchor="end" class="d-ts">10⁻²</text><line x1="100" y1="165.0" x2="610" y2="165.0" class="d-axis"/><text x="90" y="169.0" text-anchor="end" class="d-ts">1</text><line x1="100" y1="115.0" x2="610" y2="115.0" class="d-axis"/><text x="90" y="119.0" text-anchor="end" class="d-ts">10²</text><line x1="100" y1="65.0" x2="610" y2="65.0" class="d-axis"/><text x="90" y="69.0" text-anchor="end" class="d-ts">10⁴</text><text x="100.0" y="310" text-anchor="middle" class="d-ts">0</text><text x="227.5" y="310" text-anchor="middle" class="d-ts">25</text><text x="355.0" y="310" text-anchor="middle" class="d-ts">50</text><text x="482.5" y="310" text-anchor="middle" class="d-ts">75</text><text x="610.0" y="310" text-anchor="middle" class="d-ts">100</text><text x="355.0" y="332" text-anchor="middle" class="d-t">steps back in time (k)</text><text x="22" y="165.0" text-anchor="middle" class="d-t" transform="rotate(-90 22 165.0)">size of the signal (log scale)</text><polyline points="100.0,165.0 105.1,166.1 110.2,167.3 115.3,168.4 120.4,169.6 125.5,170.7 130.6,171.9 135.7,173.0 140.8,174.2 145.9,175.3 151.0,176.4 156.1,177.6 161.2,178.7 166.3,179.9 171.4,181.0 176.5,182.2 181.6,183.3 186.7,184.4 191.8,185.6 196.9,186.7 202.0,187.9 207.1,189.0 212.2,190.2 217.3,191.3 222.4,192.5 227.5,193.6 232.6,194.7 237.7,195.9 242.8,197.0 247.9,198.2 253.0,199.3 258.1,200.5 263.2,201.6 268.3,202.7 273.4,203.9 278.5,205.0 283.6,206.2 288.7,207.3 293.8,208.5 298.9,209.6 304.0,210.8 309.1,211.9 314.2,213.0 319.3,214.2 324.4,215.3 329.5,216.5 334.6,217.6 339.7,218.8 344.8,219.9 349.9,221.1 355.0,222.2 360.1,223.3 365.2,224.5 370.3,225.6 375.4,226.8 380.5,227.9 385.6,229.1 390.7,230.2 395.8,231.3 400.9,232.5 406.0,233.6 411.1,234.8 416.2,235.9 421.3,237.1 426.4,238.2 431.5,239.4 436.6,240.5 441.7,241.6 446.8,242.8 451.9,243.9 457.0,245.1 462.1,246.2 467.2,247.4 472.3,248.5 477.4,249.7 482.5,250.8 487.6,251.9 492.7,253.1 497.8,254.2 502.9,255.4 508.0,256.5 513.1,257.7 518.2,258.8 523.3,259.9 528.4,261.1 533.5,262.2 538.6,263.4 543.7,264.5 548.8,265.7 553.9,266.8 559.0,268.0 564.1,269.1 569.2,270.2 574.3,271.4 579.4,272.5 584.5,273.7 589.6,274.8 594.7,276.0 599.8,277.1 604.9,278.2 610.0,279.4" class="d-curve"/><polyline points="100.0,165.0 105.1,165.0 110.2,165.0 115.3,165.0 120.4,165.0 125.5,165.0 130.6,165.0 135.7,165.0 140.8,165.0 145.9,165.0 151.0,165.0 156.1,165.0 161.2,165.0 166.3,165.0 171.4,165.0 176.5,165.0 181.6,165.0 186.7,165.0 191.8,165.0 196.9,165.0 202.0,165.0 207.1,165.0 212.2,165.0 217.3,165.0 222.4,165.0 227.5,165.0 232.6,165.0 237.7,165.0 242.8,165.0 247.9,165.0 253.0,165.0 258.1,165.0 263.2,165.0 268.3,165.0 273.4,165.0 278.5,165.0 283.6,165.0 288.7,165.0 293.8,165.0 298.9,165.0 304.0,165.0 309.1,165.0 314.2,165.0 319.3,165.0 324.4,165.0 329.5,165.0 334.6,165.0 339.7,165.0 344.8,165.0 349.9,165.0 355.0,165.0 360.1,165.0 365.2,165.0 370.3,165.0 375.4,165.0 380.5,165.0 385.6,165.0 390.7,165.0 395.8,165.0 400.9,165.0 406.0,165.0 411.1,165.0 416.2,165.0 421.3,165.0 426.4,165.0 431.5,165.0 436.6,165.0 441.7,165.0 446.8,165.0 451.9,165.0 457.0,165.0 462.1,165.0 467.2,165.0 472.3,165.0 477.4,165.0 482.5,165.0 487.6,165.0 492.7,165.0 497.8,165.0 502.9,165.0 508.0,165.0 513.1,165.0 518.2,165.0 523.3,165.0 528.4,165.0 533.5,165.0 538.6,165.0 543.7,165.0 548.8,165.0 553.9,165.0 559.0,165.0 564.1,165.0 569.2,165.0 574.3,165.0 579.4,165.0 584.5,165.0 589.6,165.0 594.7,165.0 599.8,165.0 604.9,165.0 610.0,165.0" class="d-mid"/><polyline points="100.0,165.0 105.1,164.0 110.2,162.9 115.3,161.9 120.4,160.9 125.5,159.8 130.6,158.8 135.7,157.8 140.8,156.7 145.9,155.7 151.0,154.7 156.1,153.6 161.2,152.6 166.3,151.5 171.4,150.5 176.5,149.5 181.6,148.4 186.7,147.4 191.8,146.4 196.9,145.3 202.0,144.3 207.1,143.3 212.2,142.2 217.3,141.2 222.4,140.2 227.5,139.1 232.6,138.1 237.7,137.1 242.8,136.0 247.9,135.0 253.0,134.0 258.1,132.9 263.2,131.9 268.3,130.9 273.4,129.8 278.5,128.8 283.6,127.7 288.7,126.7 293.8,125.7 298.9,124.6 304.0,123.6 309.1,122.6 314.2,121.5 319.3,120.5 324.4,119.5 329.5,118.4 334.6,117.4 339.7,116.4 344.8,115.3 349.9,114.3 355.0,113.3 360.1,112.2 365.2,111.2 370.3,110.2 375.4,109.1 380.5,108.1 385.6,107.1 390.7,106.0 395.8,105.0 400.9,103.9 406.0,102.9 411.1,101.9 416.2,100.8 421.3,99.8 426.4,98.8 431.5,97.7 436.6,96.7 441.7,95.7 446.8,94.6 451.9,93.6 457.0,92.6 462.1,91.5 467.2,90.5 472.3,89.5 477.4,88.4 482.5,87.4 487.6,86.4 492.7,85.3 497.8,84.3 502.9,83.2 508.0,82.2 513.1,81.2 518.2,80.1 523.3,79.1 528.4,78.1 533.5,77.0 538.6,76.0 543.7,75.0 548.8,73.9 553.9,72.9 559.0,71.9 564.1,70.8 569.2,69.8 574.3,68.8 579.4,67.7 584.5,66.7 589.6,65.7 594.7,64.6 599.8,63.6 604.9,62.6 610.0,61.5" class="d-warn"/><text x="620" y="65.51828710443732" text-anchor="start" class="d-t">× 1.1 per step: explodes</text><text x="620" y="169.0" text-anchor="start" class="d-t">× 1.0: the knife edge</text><text x="620" y="283.3937264016878" text-anchor="start" class="d-t">× 0.9 per step: vanishes</text></svg><div class="figcap">Figure 2.2: The same number multiplied again and again. Backpropagation through time does exactly this to the gradient.</div></div>

The same number, multiplied repeatedly:

| Factor per step | After 10 steps | After 50 steps | After 100 steps |
|---|---|---|---|
| 0.9 | 0.35 | 0.005 | 0.00003 |
| 1.0 | 1 | 1 | 1 |
| 1.1 | 2.6 | 117 | 13,781 |

Only a factor near 1.0 keeps a signal alive, and nothing in training holds it there.

Why is this worse than in an ordinary deep network? Because the weights are *shared*. The same matrix is applied again and again, so its effect compounds, like `W` raised to a high power. In a feed-forward network each layer has different weights, and the factors vary.

Two consequences:

* **Vanishing gradients.** Early tokens stop influencing learning. The model cannot connect a word to something 50 steps earlier.
* **Exploding gradients.** Updates become huge and training diverges. The standard fix is **gradient clipping**: cap the gradient's size.

Clipping solves exploding. Nothing so cheap solves vanishing. That needed a new architecture.

A common workaround is **truncated BPTT**: backpropagate through only the last *K* steps. It is cheap, and it caps how far back learning can reach.

### Two more limits: sequential and bottlenecked

**It cannot run in parallel.** Step *t* needs `h(t-1)`, which needs `h(t-2)`, and so on. A GPU is built to do thousands of things at once, and an RNN hands it one step at a time. Training time grows with sequence length.

**One vector carries everything.** In the classic translation setup, an encoder RNN reads the whole source sentence. Its final state is handed to a decoder RNN, which writes the translation. That final state is one fixed-size vector, whether the sentence has 5 words or 50. Quality dropped as sentences got longer.

<div class="fig"><svg viewBox="0 0 830 236" role="img" aria-label="Encoder-decoder RNN with a single context vector, and attention looking back at every encoder state"><defs><marker id="f23a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f23r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><rect x="10" y="62" width="82" height="46" rx="8" class="d-box"/><text x="51.0" y="90.0" text-anchor="middle" class="d-t">The</text><rect x="108" y="62" width="82" height="46" rx="8" class="d-box"/><text x="149.0" y="90.0" text-anchor="middle" class="d-t">cat</text><rect x="206" y="62" width="82" height="46" rx="8" class="d-box"/><text x="247.0" y="90.0" text-anchor="middle" class="d-t">sat</text><rect x="304" y="62" width="82" height="46" rx="8" class="d-box"/><text x="345.0" y="90.0" text-anchor="middle" class="d-t">down</text><line x1="94" y1="85" x2="105" y2="85" class="d-line" marker-end="url(#f23a)"/><line x1="192" y1="85" x2="203" y2="85" class="d-line" marker-end="url(#f23a)"/><line x1="290" y1="85" x2="301" y2="85" class="d-line" marker-end="url(#f23a)"/><line x1="388" y1="85" x2="400" y2="85" class="d-line" marker-end="url(#f23a)"/><rect x="402" y="56" width="110" height="58" rx="8" class="d-hi"/><text x="457.0" y="82.0" text-anchor="middle" class="d-t">one vector</text><text x="457.0" y="99.0" text-anchor="middle" class="d-ts">whole sentence</text><line x1="514" y1="85" x2="537" y2="85" class="d-line" marker-end="url(#f23a)"/><rect x="540" y="62" width="82" height="46" rx="8" class="d-box"/><text x="581.0" y="90.0" text-anchor="middle" class="d-t">y1</text><rect x="638" y="62" width="82" height="46" rx="8" class="d-box"/><text x="679.0" y="90.0" text-anchor="middle" class="d-t">y2</text><rect x="736" y="62" width="82" height="46" rx="8" class="d-box"/><text x="777.0" y="90.0" text-anchor="middle" class="d-t">y3</text><line x1="624" y1="85" x2="635" y2="85" class="d-line" marker-end="url(#f23a)"/><line x1="722" y1="85" x2="733" y2="85" class="d-line" marker-end="url(#f23a)"/><text x="173" y="48" text-anchor="middle" class="d-h">Encoder RNN reads the source</text><text x="457" y="40" text-anchor="middle" class="d-h">bottleneck</text><text x="681" y="48" text-anchor="middle" class="d-h">Decoder RNN writes the output</text><path d="M51 110 Q352 240 652 111" class="d-att" stroke-dasharray="5 4" marker-end="url(#f23r)"/><path d="M149 110 Q410 223 670 111" class="d-att" stroke-dasharray="5 4" marker-end="url(#f23r)"/><path d="M247 110 Q468 205 688 111" class="d-att" stroke-dasharray="5 4" marker-end="url(#f23r)"/><path d="M345 110 Q526 187 706 111" class="d-att" stroke-dasharray="5 4" marker-end="url(#f23r)"/><text x="415" y="218" text-anchor="middle" class="d-ts">Attention (added to RNNs in 2014): a decoder step may look back at every encoder state</text></svg><div class="figcap">Figure 2.3: The encoder-decoder RNN forces the whole source sentence through one vector. Attention was added to fix that.</div></div>

The fix, proposed in 2014, was to let the decoder look back at *every* encoder state and weight them by relevance. That is attention. It first appeared as an add-on to RNNs. Three years later the Transformer showed that the RNN underneath was no longer needed (§4 and §5).

### LSTM: gates and a conveyor belt

The **LSTM** (1997) attacks vanishing gradients directly. It adds a second state, the **cell state** *c*, which acts as protected long-term memory. The hidden state *h* is the working output.

Three **gates** control the cell. Each gate outputs numbers between 0 and 1 for every memory slot, like a dimmer switch.

* **Forget gate:** how much of the old memory to keep.
* **Input gate:** how much of the new candidate to write.
* **Output gate:** how much of the memory to reveal.

<div class="fig"><svg viewBox="0 0 780 360" role="img" aria-label="LSTM cell with forget, input and output gates acting on a cell state conveyor belt"><defs><marker id="f24a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f24r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><line x1="20" y1="70" x2="736" y2="70" class="d-acc" marker-end="url(#f24r)"/><text x="20" y="44" text-anchor="start" class="d-h">cell state c(t-1)</text><text x="740" y="44" text-anchor="end" class="d-h">c(t)</text><circle cx="200" cy="70" r="14" class="d-box"/><text x="200" y="75" text-anchor="middle" class="d-t">×</text><text x="200" y="46" text-anchor="middle" class="d-ts">forget old</text><rect x="158" y="200" width="84" height="46" rx="8" class="d-box"/><text x="200.0" y="220.0" text-anchor="middle" class="d-t">σ</text><text x="200.0" y="237.0" text-anchor="middle" class="d-ts">forget</text><line x1="200" y1="198" x2="200" y2="86" class="d-line" marker-end="url(#f24a)"/><circle cx="360" cy="140" r="14" class="d-box"/><text x="360" y="145" text-anchor="middle" class="d-t">×</text><circle cx="360" cy="70" r="14" class="d-box"/><text x="360" y="75" text-anchor="middle" class="d-t">+</text><text x="360" y="46" text-anchor="middle" class="d-ts">write new</text><rect x="278" y="200" width="84" height="46" rx="8" class="d-box"/><text x="320.0" y="220.0" text-anchor="middle" class="d-t">σ</text><text x="320.0" y="237.0" text-anchor="middle" class="d-ts">input</text><rect x="398" y="200" width="84" height="46" rx="8" class="d-box"/><text x="440.0" y="220.0" text-anchor="middle" class="d-t">tanh</text><text x="440.0" y="237.0" text-anchor="middle" class="d-ts">candidate</text><path d="M320 198 V140 H344" class="d-line" marker-end="url(#f24a)"/><path d="M440 198 V140 H376" class="d-line" marker-end="url(#f24a)"/><line x1="360" y1="124" x2="360" y2="86" class="d-line" marker-end="url(#f24a)"/><circle cx="640" cy="70" r="3.5" class="d-dot"/><rect x="615" y="96" width="50" height="26" rx="8" class="d-box"/><text x="640.0" y="114.0" text-anchor="middle" class="d-t">tanh</text><line x1="640" y1="70" x2="640" y2="94" class="d-line" marker-end="url(#f24a)"/><circle cx="640" cy="160" r="14" class="d-box"/><text x="640" y="165" text-anchor="middle" class="d-t">×</text><line x1="640" y1="124" x2="640" y2="144" class="d-line" marker-end="url(#f24a)"/><rect x="598" y="200" width="84" height="46" rx="8" class="d-box"/><text x="640.0" y="220.0" text-anchor="middle" class="d-t">σ</text><text x="640.0" y="237.0" text-anchor="middle" class="d-ts">output</text><line x1="640" y1="198" x2="640" y2="176" class="d-line" marker-end="url(#f24a)"/><line x1="656" y1="160" x2="736" y2="160" class="d-line" marker-end="url(#f24a)"/><text x="740" y="150" text-anchor="end" class="d-h">h(t)</text><text x="700" y="182" text-anchor="middle" class="d-ts">read out</text><line x1="20" y1="300" x2="640" y2="300" class="d-line"/><line x1="200" y1="300" x2="200" y2="248" class="d-line" marker-end="url(#f24a)"/><line x1="320" y1="300" x2="320" y2="248" class="d-line" marker-end="url(#f24a)"/><line x1="440" y1="300" x2="440" y2="248" class="d-line" marker-end="url(#f24a)"/><line x1="640" y1="300" x2="640" y2="248" class="d-line" marker-end="url(#f24a)"/><text x="20" y="290" text-anchor="start" class="d-h">h(t-1)</text><text x="350" y="324" text-anchor="middle" class="d-ts">x(t) joins h(t-1): [h(t-1), x(t)] feeds every gate</text><text x="350" y="346" text-anchor="middle" class="d-ts">Gates output numbers between 0 and 1. They act as dimmer switches.</text></svg><div class="figcap">Figure 2.4: An LSTM cell. The cell state on top is a conveyor belt. Gates decide what is removed, written and read out.</div></div>

```
f = σ( W_f · [h(t-1), x(t)] + b_f )      forget gate
i = σ( W_i · [h(t-1), x(t)] + b_i )      input gate
g = tanh( W_g · [h(t-1), x(t)] + b_g )   candidate memory
o = σ( W_o · [h(t-1), x(t)] + b_o )      output gate

c(t) = f ⊙ c(t-1) + i ⊙ g                new memory
h(t) = o ⊙ tanh( c(t) )                  output
```

(⊙ means element by element.)

**One step, with numbers.** Say the old memory is `c(t-1) = 1.0` and the gates come out as f = 0.9, i = 0.2, o = 0.7, with candidate g = 0.5.

```
c(t) = 0.9 × 1.0 + 0.2 × 0.5 = 1.00
h(t) = 0.7 × tanh(1.00)      = 0.7 × 0.762 = 0.533
```

The cell kept 90% of its old memory and wrote a little of the new candidate.

**Why this fixes vanishing gradients.** Look at the update: `c(t) = f ⊙ c(t-1) + ...`. The memory is updated by *adding*, and the old memory is carried through, scaled by *f*. The gradient along the cell path is a product of *f* values, not of repeatedly squashed matrix products.

If the forget gate stays near 1, the signal survives. Over 100 steps, `0.99^100 = 0.366`, compared with `0.9^100 = 0.00003` in Figure 2.2. And the network *learns* the gate values, separately for each memory slot and each input.

This additive path is the same idea as a **residual connection** in §5: `output = x + Sublayer(x)`. The route that makes deep Transformers trainable is the route the LSTM found for long sequences.

**What it costs.** Four weight sets instead of one. With 128 inputs and a hidden size of 256, a plain RNN layer has 98,560 parameters and an LSTM layer has 394,240.

### Variants worth knowing

* **GRU** (2014). Two gates instead of three, no separate cell state. About three quarters of the LSTM's parameters, with similar accuracy on many tasks.
* **Stacked RNNs.** Feed one layer's outputs into the next layer, for depth.
* **Bidirectional RNNs.** One pass left-to-right, one right-to-left, then combine. This suits understanding tasks such as tagging, where the whole sentence is available. It cannot be used for generation, because generation has no future to read.

### RNN, LSTM and Transformer side by side

| | RNN | LSTM | Transformer |
|---|---|---|---|
| **Path between token 1 and token n** | *n* steps | *n* steps, but gated | 1 step |
| **Training across positions** | Sequential | Sequential | Parallel |
| **What the model remembers** | One small state, overwritten each step | State plus a protected cell | Every earlier token stays visible |
| **Compute per sequence** | Grows with *n* | Grows with *n* | Grows with *n*² |
| **State at inference** | Fixed size | Fixed size | Grows with length (the KV cache) |
| **Long-range recall** | Weak | Better, still limited | Direct, within the context window |

The last two rows are worth a second look. The Transformer paid for its power with a state that grows. **Recurrence is not dead**: newer designs such as state-space models (Mamba) and RWKV revive it, keeping the fixed-size state while making training parallel.

### Connecting the dots

| Direction | Section | Link |
|---|---|---|
| → | §3 Tokenization | Each x(t) is one token's embedding. When tokens were characters, sequences were long and every extra step cost an RNN dearly |
| → | §4 Attention | Attention began as a fix for the one-vector bottleneck (Figure 2.3). Self-attention then replaced the recurrence entirely |
| → | §5 The Transformer | The LSTM's additive cell path and the Transformer's residual connections are the same idea. Positional encoding exists because recurrence gave order for free and attention does not. Parallel training removes the sequential limit |
| → | §7 Agents | An RNN's hidden state is memory that is implicit and fixed in size. Agents make memory explicit and external |
| → | §8 Ops | A recurrent model needs constant memory per step. A Transformer's KV cache grows. That difference drives serving cost for long inputs |

### Try it, then check yourself

```python
import numpy as np

# 1. A one-number RNN forgets
w_x, w_h = 1.0, 0.5
h = 0.0
for t, x in enumerate([2.0, 0, 0, 0, 0], start=1):
    h = np.tanh(w_x * x + w_h * h)
    print(t, round(h, 4))

# 2. Repeated multiplication
for factor in (0.9, 1.0, 1.1):
    print(factor, [round(factor ** k, 5) for k in (10, 50, 100)])

# 3. One LSTM step with the gates given
c_prev, f, i, g, o = 1.0, 0.9, 0.2, 0.5, 0.7
c = f * c_prev + i * g
h = o * np.tanh(c)
print(round(c, 3), round(h, 3))
```

Then answer without looking back:

* Why does using the *same* weights at every step make vanishing and exploding gradients more likely?
* Gradient clipping fixes one of the two problems. Which, and why not the other?
* Why can a Transformer train on all positions at once, while an RNN cannot?
* What does the LSTM's cell update have in common with a residual connection?
* In the encoder-decoder setup, what breaks when the source sentence is 100 words long, and what did attention add?
* Name a situation where a fixed-size recurrent state beats a growing KV cache.

---

## 3. Tokenization

### Where this fits

Neural networks do arithmetic. Text is not numbers. Something has to turn one into the other, and that something is the **tokenizer**.

It sits in front of everything else, and it quietly sets numbers that later sections depend on:

* How many tokens a text becomes: this is *n* in §4. Attention cost grows with *n*².
* How many distinct tokens exist: this is *V* in §5. It sets the size of the embedding table and the output layer.
* What each request costs in §8, because providers meter tokens.

The unit also mattered in §2. A sequential RNN pays for every extra step, so shorter sequences were always worth chasing.

### The pipeline

Four stages produce IDs. A fifth, the embedding lookup, turns IDs into vectors.

<div class="fig"><svg viewBox="0 0 800 200" role="img" aria-label="Tokenization pipeline from raw text to embeddings"><defs><marker id="f31a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="10" y="70" width="110" height="54" rx="8" class="d-box"/><text x="65.0" y="94.0" text-anchor="middle" class="d-t">Raw text</text><text x="65.0" y="111.0" text-anchor="middle" class="d-ts">what you type</text><text x="65.0" y="148" text-anchor="middle" class="d-ex">unbelievable!</text><line x1="122" y1="97" x2="141" y2="97" class="d-line" marker-end="url(#f31a)"/><rect x="144" y="70" width="110" height="54" rx="8" class="d-box"/><text x="199.0" y="94.0" text-anchor="middle" class="d-t">Normalize</text><text x="199.0" y="111.0" text-anchor="middle" class="d-ts">often a no-op</text><text x="199.0" y="148" text-anchor="middle" class="d-ex">unbelievable!</text><line x1="256" y1="97" x2="275" y2="97" class="d-line" marker-end="url(#f31a)"/><rect x="278" y="70" width="110" height="54" rx="8" class="d-box"/><text x="333.0" y="94.0" text-anchor="middle" class="d-t">Pre-tokenize</text><text x="333.0" y="111.0" text-anchor="middle" class="d-ts">split into chunks</text><text x="333.0" y="148" text-anchor="middle" class="d-ex">unbelievable | !</text><line x1="390" y1="97" x2="409" y2="97" class="d-line" marker-end="url(#f31a)"/><rect x="412" y="70" width="110" height="54" rx="8" class="d-hi"/><text x="467.0" y="94.0" text-anchor="middle" class="d-t">Subword split</text><text x="467.0" y="111.0" text-anchor="middle" class="d-ts">apply the merges</text><text x="467.0" y="148" text-anchor="middle" class="d-ex">un|believ|able|!</text><line x1="524" y1="97" x2="543" y2="97" class="d-line" marker-end="url(#f31a)"/><rect x="546" y="70" width="110" height="54" rx="8" class="d-box"/><text x="601.0" y="94.0" text-anchor="middle" class="d-t">Token IDs</text><text x="601.0" y="111.0" text-anchor="middle" class="d-ts">vocabulary lookup</text><text x="601.0" y="148" text-anchor="middle" class="d-ex">412 9087 633 7</text><line x1="658" y1="97" x2="677" y2="97" class="d-line" marker-end="url(#f31a)"/><rect x="680" y="70" width="110" height="54" rx="8" class="d-box"/><text x="735.0" y="94.0" text-anchor="middle" class="d-t">Embeddings</text><text x="735.0" y="111.0" text-anchor="middle" class="d-ts">rows of table E</text><text x="735.0" y="148" text-anchor="middle" class="d-ex">4 × d matrix</text><path d="M10 58 V50 H522 V58" class="d-axis" fill="none"/><text x="266.0" y="40" text-anchor="middle" class="d-h">Tokenizer: built by counting, then frozen</text><path d="M546 58 V50 H790 V58" class="d-axis" fill="none"/><text x="668.0" y="40" text-anchor="middle" class="d-h">Model: learned</text><text x="10" y="186" text-anchor="start" class="d-ts">Example text and IDs are illustrative. Real IDs depend on the tokenizer.</text></svg><div class="figcap">Figure 3.1: The path from text to vectors. The first four stages are fixed before the model is trained.</div></div>

The tokenizer is **not neural**. It is built by counting, once, before the model exists. Then it is frozen. The model is trained afterwards, on text already converted to IDs by that tokenizer.

### Choosing the unit

| Unit | Pro | Con |
|---|---|---|
| **Word** | Simple, short sequences | Huge vocabulary. Unseen words become an unknown token |
| **Character** | Tiny vocabulary, no unknowns | Very long sequences |
| **Subword** (BPE, WordPiece, Unigram) | Common words stay whole, rare words split into known pieces | Needs a trained vocabulary. Splits can look odd |
| **Byte** | 256 symbols cover any text in any language. Nothing is ever unknown | Longer sequences, unless merges are learned on top |

Modern LLMs mostly use **byte-level BPE**: subword merges, with bytes as the starting alphabet.

### How a tokenizer is trained

Training a tokenizer is a series of design decisions, then one counting algorithm.

| Decision | What it controls | Typical choice |
|---|---|---|
| **Training corpus** | Which languages, code and jargon get efficient tokens | A sample of the model's own training data |
| **Normalization** | Unicode form, case, whitespace | Light cleanup. Modern LLMs rarely lowercase |
| **Pre-tokenization** | Boundaries that merges may not cross | A regex that separates words, numbers and punctuation |
| **Base alphabet** | The smallest symbols. Anything outside it would be unknown | 256 bytes |
| **Algorithm** | How new pieces are chosen | BPE is the most common |
| **Vocabulary size *V*** | When to stop | Tens of thousands up to 100,000+ |
| **Special tokens** | Control symbols reserved up front | End-of-text, padding, chat markers |

The corpus decision matters most. **A tokenizer is a statistical summary of the text it was trained on.** Whatever was common gets short codes. Whatever was rare gets split into many small pieces.

### BPE training, step by step

Byte-pair encoding began as a data-compression trick: replace the most common pair of symbols with a new symbol. A tokenizer applies the same idea to text.

1. **Count words** in the corpus. (Counting unique words and their frequencies avoids rescanning raw text.)
2. **Start** with each word split into base symbols: characters or bytes.
3. **Count every adjacent pair** of symbols, weighted by word frequency.
4. **Merge the most frequent pair** into one new symbol. Add it to the vocabulary and record the merge.
5. **Repeat** from step 3 until the vocabulary reaches the target size *V*.

The output is two things: a **vocabulary** and an **ordered list of merges**. There is no gradient and no neural network. It is counting.

<div class="fig"><svg viewBox="0 0 760 330" role="img" aria-label="How the word newest is built up by successive BPE merges"><text x="10" y="22" text-anchor="start" class="d-h">The word "newest" as the merges are learned (merges 3 and 4 do not touch this word)</text><text x="10" y="63" text-anchor="start" class="d-t">start: characters</text><rect x="290" y="40" width="36" height="34" rx="8" class="d-box"/><text x="308.0" y="62.0" text-anchor="middle" class="d-t">n</text><rect x="331" y="40" width="36" height="34" rx="8" class="d-box"/><text x="349.0" y="62.0" text-anchor="middle" class="d-t">e</text><rect x="372" y="40" width="36" height="34" rx="8" class="d-box"/><text x="390.0" y="62.0" text-anchor="middle" class="d-t">w</text><rect x="413" y="40" width="36" height="34" rx="8" class="d-box"/><text x="431.0" y="62.0" text-anchor="middle" class="d-t">e</text><rect x="454" y="40" width="36" height="34" rx="8" class="d-box"/><text x="472.0" y="62.0" text-anchor="middle" class="d-t">s</text><rect x="495" y="40" width="36" height="34" rx="8" class="d-box"/><text x="513.0" y="62.0" text-anchor="middle" class="d-t">t</text><text x="10" y="109" text-anchor="start" class="d-t">merge 1:  e + s → es</text><rect x="290" y="86" width="36" height="34" rx="8" class="d-box"/><text x="308.0" y="108.0" text-anchor="middle" class="d-t">n</text><rect x="331" y="86" width="36" height="34" rx="8" class="d-box"/><text x="349.0" y="108.0" text-anchor="middle" class="d-t">e</text><rect x="372" y="86" width="36" height="34" rx="8" class="d-box"/><text x="390.0" y="108.0" text-anchor="middle" class="d-t">w</text><rect x="413" y="86" width="60" height="34" rx="8" class="d-hi"/><text x="443.0" y="108.0" text-anchor="middle" class="d-t">es</text><rect x="478" y="86" width="36" height="34" rx="8" class="d-box"/><text x="496.0" y="108.0" text-anchor="middle" class="d-t">t</text><text x="10" y="155" text-anchor="start" class="d-t">merge 2:  es + t → est</text><rect x="290" y="132" width="36" height="34" rx="8" class="d-box"/><text x="308.0" y="154.0" text-anchor="middle" class="d-t">n</text><rect x="331" y="132" width="36" height="34" rx="8" class="d-box"/><text x="349.0" y="154.0" text-anchor="middle" class="d-t">e</text><rect x="372" y="132" width="36" height="34" rx="8" class="d-box"/><text x="390.0" y="154.0" text-anchor="middle" class="d-t">w</text><rect x="413" y="132" width="84" height="34" rx="8" class="d-hi"/><text x="455.0" y="154.0" text-anchor="middle" class="d-t">est</text><line x1="10" y1="172" x2="750" y2="172" class="d-dash"/><text x="750" y="188" text-anchor="end" class="d-ts">a budget of 4 merges stops here</text><text x="10" y="201" text-anchor="start" class="d-t">merge 5:  e + w → ew</text><rect x="290" y="178" width="36" height="34" rx="8" class="d-box"/><text x="308.0" y="200.0" text-anchor="middle" class="d-t">n</text><rect x="331" y="178" width="60" height="34" rx="8" class="d-hi"/><text x="361.0" y="200.0" text-anchor="middle" class="d-t">ew</text><rect x="396" y="178" width="84" height="34" rx="8" class="d-box"/><text x="438.0" y="200.0" text-anchor="middle" class="d-t">est</text><text x="10" y="247" text-anchor="start" class="d-t">merge 6:  ew + est → ewest</text><rect x="290" y="224" width="36" height="34" rx="8" class="d-box"/><text x="308.0" y="246.0" text-anchor="middle" class="d-t">n</text><rect x="331" y="224" width="132" height="34" rx="8" class="d-hi"/><text x="397.0" y="246.0" text-anchor="middle" class="d-t">ewest</text><text x="10" y="293" text-anchor="start" class="d-t">merge 7:  n + ewest → newest</text><rect x="290" y="270" width="156" height="34" rx="8" class="d-hi"/><text x="368.0" y="292.0" text-anchor="middle" class="d-t">newest</text></svg><div class="figcap">Figure 3.2: BPE builds big tokens out of small ones, one merge at a time. The highlighted token is the one just created.</div></div>

**Worked example.** A toy corpus of four words, with counts:

| Word | Count | Starting symbols |
|---|---|---|
| low | 5 | l o w |
| lower | 2 | l o w e r |
| newest | 6 | n e w e s t |
| widest | 3 | w i d e s t |

There are 10 base symbols: d, e, i, l, n, o, r, s, t, w. Now run the loop. When two pairs tie, take the alphabetically first.

| Merge | Pair | Count | New token | Why |
|---|---|---|---|---|
| 1 | e + s | 9 | `es` | In "newest" (6) and "widest" (3) |
| 2 | es + t | 9 | `est` | Same words |
| 3 | l + o | 7 | `lo` | In "low" (5) and "lower" (2) |
| 4 | lo + w | 7 | `low` | Same words |
| 5 | e + w | 6 | `ew` | In "newest" |
| 6 | ew + est | 6 | `ewest` | In "newest" |
| 7 | n + ewest | 6 | `newest` | The whole word |

Merges 1 and 2 are the useful ones. "est" is a real suffix, and it was learned from nothing but counts.

**The stopping rule is the vocabulary size.** Suppose the budget is 10 base symbols plus 4 merges, so *V* = 14. Stop after merge 4. The vocabulary is:

```
d e i l n o r s t w   es est lo low
```

IDs are handed out in that order: base symbols first (0-9), then merges (10-13). GPT-2 does the same. Its 50,257 tokens are 256 bytes, plus 50,000 merges, plus 1 end-of-text token.

**Using the trained tokenizer.** To encode a word, split it into base symbols, then apply the merges **in the order they were learned**. The merge list is a priority list. A trained tokenizer is applied, never retrained.

| Word | Pieces with *V* = 14 |
|---|---|
| low | `low` |
| lower | `low` `e` `r` |
| newest | `n` `e` `w` `est` |
| widest | `w` `i` `d` `est` |
| **lowest** (never seen in training) | `low` `est` |
| **newer** (never seen in training) | `n` `e` `w` `e` `r` |

Two lessons. An unseen word is not a failure: "lowest" decomposes into pieces the tokenizer already knows. And "newer" shows the cost of a small vocabulary: with only 4 merges, it falls back to nearly single characters.

### Other training recipes

BPE is not the only way to choose pieces.

| Method | Direction | How pieces are chosen | Seen in |
|---|---|---|---|
| **BPE** | Bottom-up | Merge the most frequent pair | GPT-2 onwards, Llama 3 (byte-level) |
| **WordPiece** | Bottom-up | Merge the pair with the best score: count(ab) / (count(a) × count(b)). It favors pairs whose parts rarely appear apart | BERT. Continuation pieces are marked with `##` |
| **Unigram** | Top-down | Start with a large vocabulary. Repeatedly drop the tokens whose removal hurts corpus likelihood least | T5 and others, via SentencePiece |

**SentencePiece** is a library that trains BPE or Unigram directly on raw text. It treats whitespace as an ordinary symbol, so it needs no language-specific pre-tokenization.

Unigram keeps probabilities, so one word can have several valid splits. It picks the most probable, or samples one during training as a form of regularization.

### Vocabulary size: the trade-off

*V* is a dial. Both ends cost something.

| | Small *V* | Large *V* |
|---|---|---|
| Tokens per text (*n*) | More. Attention cost grows as *n*² (§4) | Fewer. More text fits in the context window |
| Embedding and output tables (§5) | Small | Large: *V* rows of *d* numbers each |
| Rare tokens | Few | Many, each seen only a handful of times in training, so poorly learned |

For English text, GPT-style tokenizers produce very roughly one token per 0.75 words. Languages and scripts that were thin in the tokenizer's corpus need many more tokens for the same meaning. That means higher cost and less usable context for those users.

<div class="fig"><svg viewBox="0 0 760 190" role="img" aria-label="Embedding table parameters for three vocabulary sizes"><text x="10" y="22" text-anchor="start" class="d-h">Embedding table size at d = 768 (number of parameters)</text><text x="180" y="64" text-anchor="end" class="d-t">32,000</text><rect x="190" y="44" width="117.3" height="28" rx="5" class="d-bar"/><text x="315.2654690618763" y="64" text-anchor="start" class="d-t">24.6M</text><text x="180" y="108" text-anchor="end" class="d-t">50,257 (GPT-2)</text><rect x="190" y="88" width="184.2" height="28" rx="5" class="d-bar"/><text x="382.16908370758483" y="108" text-anchor="start" class="d-t">38.6M</text><text x="180" y="152" text-anchor="end" class="d-t">128,256 (Llama 3)</text><rect x="190" y="132" width="470.0" height="28" rx="5" class="d-bar"/><text x="668.0" y="152" text-anchor="start" class="d-t">98.5M</text><text x="10" y="178" text-anchor="start" class="d-ts">Vocabulary size is linear in cost: the table has V rows of d numbers.</text></svg><div class="figcap">Figure 3.3: What a bigger vocabulary costs in the embedding table alone. The output layer costs the same again unless the two are shared.</div></div>

### From IDs to vectors

After the tokenizer's work is done, the model sees only integers. The first layer is a lookup table **E** with *V* rows and *d* columns. Token ID *t* selects row *t*.

Continuing the toy example, "lowest" becomes `low` `est`, which are IDs 13 and 11. With *d* = 3:

```
ID 13 (low)  ->  E[13] = [ 0.31, -0.52, 0.08]
ID 11 (est)  ->  E[11] = [-0.17,  0.44, 0.90]
```

Stack the rows and you have **X**, a 2×3 matrix. This is exactly the input that §4 starts from. (These values are made up. In a real model they are learned during training.)

Notice the division of labor. The **tokenizer** is statistics, and it is fixed. The **embeddings** are learned, and they keep changing until training ends. You cannot swap in a different tokenizer later: every row of **E** was learned for a specific token.

**Special tokens.** The vocabulary also holds control symbols that never come from ordinary text:

* **End-of-text** (GPT-2 calls it `<|endoftext|>`): marks where one document ends and the next begins.
* **Begin / end of sequence:** frame a single input or output.
* **Padding:** fills a batch to equal length. The model is told to ignore it.
* **Chat and tool markers:** role labels and tool-call delimiters are built from reserved tokens plus a template. Agent frameworks depend on that exact formatting.

### Quirks you will meet

Most strange model behavior around text has the tokenizer behind it.

* **Spaces are part of tokens.** `" cat"` (with a leading space) and `"cat"` are different tokens with different IDs. A stray trailing space in a prompt can change the output.
* **Models do not see letters.** Asking how many r's are in "strawberry" asks about characters the model never saw. It saw a few chunks.
* **Numbers are cut at arbitrary points.** "12345" may become `123` `45`, depending on the tokenizer. This is one reason arithmetic is harder than it looks.
* **Unequal cost across languages.** The same sentence can need several times more tokens in an under-represented language.
* **Under-trained tokens.** Some vocabulary entries appear in the vocabulary but almost never in the training data. They can behave erratically when they show up.
* **Tokenizer and model are a pair.** Use the wrong tokenizer version and you get garbage with no error message.

### Connecting the dots

| Direction | Section | Link |
|---|---|---|
| ← | §2 RNN and LSTM | Sequential models pay for every step, so the choice of unit (characters vs words vs subwords) set how hard long sequences hurt |
| → | §4 Attention | *n* is the number of tokens. A more efficient tokenizer shrinks the *n*² grid directly |
| → | §5 The Transformer | The embedding table is the first layer. Vocabulary size sets it and the output layer. In GPT-2 small it is nearly a third of all parameters |
| → | §6 Diffusion | Images get their own version of this step: pixels are cut into patches or compressed into latent codes before the model sees them |
| → | §7 Agents | The context window is measured in tokens. Tool-call formats rest on special tokens and templates |
| → | §8 Ops | Token counts drive cost and latency. The tokenizer version is part of the model artifact and must travel with it |

### Try it, then check yourself

This is a complete BPE trainer. It reproduces the table above.

```python
from collections import Counter

def merge_pair(syms, pair):
    out, i = [], 0
    while i < len(syms):
        if i < len(syms) - 1 and (syms[i], syms[i + 1]) == pair:
            out.append(syms[i] + syms[i + 1])
            i += 2
        else:
            out.append(syms[i])
            i += 1
    return out

def train_bpe(word_counts, num_merges):
    words = {w: list(w) for w in word_counts}
    merges = []
    for _ in range(num_merges):
        pairs = Counter()
        for w, syms in words.items():
            for pair in zip(syms, syms[1:]):
                pairs[pair] += word_counts[w]
        if not pairs:
            break
        top = max(pairs.values())
        best = min(p for p, c in pairs.items() if c == top)  # ties: alphabetical
        merges.append(best)
        words = {w: merge_pair(s, best) for w, s in words.items()}
    return merges

def encode(word, merges):
    syms = list(word)
    for pair in merges:
        syms = merge_pair(syms, pair)
    return syms

corpus = {"low": 5, "lower": 2, "newest": 6, "widest": 3}
merges = train_bpe(corpus, 4)
print(merges)                     # [('e','s'), ('es','t'), ('l','o'), ('lo','w')]
print(encode("lowest", merges))   # ['low', 'est']
print(encode("newer", merges))    # ['n', 'e', 'w', 'e', 'r']
```

Then answer without looking back:

* Why are pairs counted *weighted by word frequency*, not once per distinct word?
* Change the budget to 7 merges. What does "newer" become? What does the vocabulary cost?
* A byte-level BPE has 100,000 merges and 5 special tokens. What is *V*?
* Why is `" cat"` a different token from `"cat"`?
* Why can't you swap a trained model's tokenizer for a "better" one?
* A language was rare in the tokenizer's corpus. What happens to its users, and why?

---

## 4. Attention

### Where this fits

Two things are already on the table.

From **§2**: an RNN passes information along one step at a time. Token 50 hears about token 1 only after 49 handoffs. It is also slow, because step *t* must wait for step *t-1*.

From **§3**: text has become integer IDs, and each ID has become an embedding vector. Those vectors are what attention works on.

Attention is the fix for the §2 wall, applied to the §3 vectors.

### The idea

> Every token looks at every other token directly, and decides how much each one matters.

Think of a lookup in a library.

* **Query:** the question on your sticky note.
* **Key:** the label on each book's spine.
* **Value:** what is inside each book.

You compare your note with every spine and score the matches. Then you read a blend of all the books, weighted by those scores.

If you think in code: a dictionary returns one value for an exact key match. Attention is a *soft* dictionary. It returns a weighted average of all values, weighted by how close the query is to each key.

<div class="fig"><svg viewBox="0 0 720 290" role="img" aria-label="RNN passes information one hop at a time; attention reads every token directly"><defs><marker id="f1a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><text x="20" y="24" class="d-h">RNN: information moves one hop at a time</text><rect x="40" y="40" width="100" height="40" rx="8" class="d-hi"/><text x="90" y="65" text-anchor="middle" class="d-t">The</text><line x1="142" y1="60" x2="166" y2="60" class="d-acc" marker-end="url(#f1a)"/><rect x="170" y="40" width="100" height="40" rx="8" class="d-box"/><text x="220" y="65" text-anchor="middle" class="d-t">cat</text><line x1="272" y1="60" x2="296" y2="60" class="d-acc" marker-end="url(#f1a)"/><rect x="300" y="40" width="100" height="40" rx="8" class="d-box"/><text x="350" y="65" text-anchor="middle" class="d-t">sat</text><line x1="402" y1="60" x2="426" y2="60" class="d-acc" marker-end="url(#f1a)"/><rect x="430" y="40" width="100" height="40" rx="8" class="d-box"/><text x="480" y="65" text-anchor="middle" class="d-t">on</text><line x1="532" y1="60" x2="556" y2="60" class="d-acc" marker-end="url(#f1a)"/><rect x="560" y="40" width="100" height="40" rx="8" class="d-hi"/><text x="610" y="65" text-anchor="middle" class="d-t">mat</text><text x="360" y="108" text-anchor="middle" class="d-ts">"The" reaches "mat" after 4 sequential hops, each waiting for the last</text><text x="20" y="140" class="d-h">Attention: every token reads every other token directly</text><rect x="40" y="200" width="100" height="40" rx="8" class="d-box"/><text x="90" y="225" text-anchor="middle" class="d-t">The</text><rect x="170" y="200" width="100" height="40" rx="8" class="d-box"/><text x="220" y="225" text-anchor="middle" class="d-t">cat</text><rect x="300" y="200" width="100" height="40" rx="8" class="d-box"/><text x="350" y="225" text-anchor="middle" class="d-t">sat</text><rect x="430" y="200" width="100" height="40" rx="8" class="d-box"/><text x="480" y="225" text-anchor="middle" class="d-t">on</text><rect x="560" y="200" width="100" height="40" rx="8" class="d-hi"/><text x="610" y="225" text-anchor="middle" class="d-t">mat</text><path d="M90 200 Q335 102 580 197" class="d-att" marker-end="url(#f1a)"/><path d="M220 200 Q410 124 600 197" class="d-att" marker-end="url(#f1a)"/><path d="M350 200 Q485 146 620 197" class="d-att" marker-end="url(#f1a)"/><path d="M480 200 Q560 168 640 197" class="d-att" marker-end="url(#f1a)"/><text x="360" y="272" text-anchor="middle" class="d-ts">"mat" reads all four tokens in a single step, and all tokens do this at the same time</text></svg><div class="figcap">Figure 4.1: Path length. An RNN needs up to n hops between two tokens. Attention needs one.</div></div>

Two consequences follow from the picture:

* **Short paths.** Any token reaches any other in one step, so long-range links no longer fade.
* **Parallel.** No token waits for another, so a GPU computes all positions at once. This is what made scale possible.

### How it works, step by step

Start with **X**: *n* tokens, each an embedding of *d* numbers.

1. **Project.** Build three versions of X using three learned matrices: **Q = X·W_Q**, **K = X·W_K**, **V = X·W_V**. Same input, three roles.
2. **Score.** Compute **S = Q·K<sup>T</sup>**. This is an *n×n* grid. Entry (*i*, *j*) says how well token *i*'s query matches token *j*'s key.
3. **Scale.** Divide by **√d_k**, where *d_k* is the length of a key vector.
4. **Softmax.** Apply it to each row. Scores become weights between 0 and 1 that sum to 1.
5. **Mix.** Multiply the weights by **V**. Each token's new vector is a weighted blend of all the value vectors.

<div class="fig"><svg viewBox="0 0 780 340" role="img" aria-label="Attention pipeline from embeddings X to output"><defs><marker id="f2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="15" y="140" width="105" height="60" rx="8" class="d-box"/><text x="67.5" y="167.0" text-anchor="middle" class="d-t">X</text><text x="67.5" y="184.0" text-anchor="middle" class="d-ts">embeddings n×d</text><rect x="185" y="30" width="115" height="56" rx="8" class="d-box"/><text x="242.5" y="55.0" text-anchor="middle" class="d-t">Q = X·W_Q</text><text x="242.5" y="72.0" text-anchor="middle" class="d-ts">what I look for</text><rect x="185" y="142" width="115" height="56" rx="8" class="d-box"/><text x="242.5" y="167.0" text-anchor="middle" class="d-t">K = X·W_K</text><text x="242.5" y="184.0" text-anchor="middle" class="d-ts">what I offer</text><rect x="185" y="254" width="115" height="56" rx="8" class="d-box"/><text x="242.5" y="279.0" text-anchor="middle" class="d-t">V = X·W_V</text><text x="242.5" y="296.0" text-anchor="middle" class="d-ts">what I carry</text><line x1="121" y1="160" x2="183" y2="70" class="d-line" marker-end="url(#f2a)"/><line x1="121" y1="170" x2="183" y2="170" class="d-line" marker-end="url(#f2a)"/><line x1="121" y1="180" x2="183" y2="282" class="d-line" marker-end="url(#f2a)"/><rect x="365" y="80" width="120" height="64" rx="8" class="d-box"/><text x="425.0" y="109.0" text-anchor="middle" class="d-t">Q·K<tspan dy="-6" font-size="10">T</tspan></text><text x="425.0" y="126.0" text-anchor="middle" class="d-ts">scores n×n</text><line x1="301" y1="62" x2="363" y2="100" class="d-line" marker-end="url(#f2a)"/><line x1="301" y1="170" x2="363" y2="124" class="d-line" marker-end="url(#f2a)"/><rect x="540" y="80" width="120" height="64" rx="8" class="d-hi"/><text x="600.0" y="109.0" text-anchor="middle" class="d-t">÷√d_k, softmax</text><text x="600.0" y="126.0" text-anchor="middle" class="d-ts">weights n×n</text><line x1="486" y1="112" x2="538" y2="112" class="d-line" marker-end="url(#f2a)"/><rect x="600" y="210" width="150" height="64" rx="8" class="d-box"/><text x="675.0" y="239.0" text-anchor="middle" class="d-t">weights · V</text><text x="675.0" y="256.0" text-anchor="middle" class="d-ts">output n×d</text><line x1="630" y1="145" x2="660" y2="208" class="d-line" marker-end="url(#f2a)"/><line x1="301" y1="282" x2="598" y2="250" class="d-line" marker-end="url(#f2a)"/><text x="20" y="325" class="d-ts">Same input X, three learned projections. Scores say who matters; V says what gets passed along.</text></svg><div class="figcap">Figure 4.2: The whole mechanism in one picture: Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V</div></div>

```
Attention(Q, K, V) = softmax(Q·K^T / √d_k) · V
```

**What comes out.** The output has the same shape as the input: *n* vectors of *d* numbers. But each vector is now *context-aware*. The vector for "bank" differs depending on whether "river" or "money" sits nearby.

**Why divide by √d_k?** A dot product of two random vectors with *d* components has variance that grows with *d*. Large scores push softmax towards one-hot, where the gradient almost vanishes. Dividing by √d_k keeps the scores in a range where softmax still learns.

### A worked example

Three tokens, vectors of length 2. These numbers are hand-picked toys. In a real model they come from learned matrices.

| Token | Q (what it looks for) | K (what it offers) | V (what it carries) |
|---|---|---|---|
| The | [1, 0] | [1, 0] | [1, 0] |
| cat | [0, 1] | [0, 2] | [0, 3] |
| sat | [1, 2] | [1, 1] | [2, 1] |

**Step 2: scores, Q·K<sup>T</sup>.** Rows are queries, columns are keys.

| | The | cat | sat |
|---|---|---|---|
| **The** | 1 | 0 | 1 |
| **cat** | 0 | 2 | 1 |
| **sat** | 1 | 4 | 3 |

**Steps 3-4: scale, then softmax.** Divide by √2 ≈ 1.41, then softmax each row.

<div class="fig"><svg viewBox="0 0 460 300" role="img" aria-label="Attention weights heatmap for the worked example"><text x="280.0" y="22" text-anchor="middle" class="d-h">Key: the token being looked at</text><text x="180.0" y="48" text-anchor="middle" class="d-t">The</text><text x="280.0" y="48" text-anchor="middle" class="d-t">cat</text><text x="380.0" y="48" text-anchor="middle" class="d-t">sat</text><text x="14" y="156.0" class="d-h" transform="rotate(-90 14 156.0)" text-anchor="middle">Query: the token asking</text><text x="118" y="97.0" text-anchor="end" class="d-t">The</text><rect x="130" y="60" width="100" height="64" class="d-cell"/><rect x="130" y="60" width="100" height="64" class="d-fill" fill-opacity="0.36"/><text x="180.0" y="97.0" text-anchor="middle" class="d-t">0.40</text><rect x="230" y="60" width="100" height="64" class="d-cell"/><rect x="230" y="60" width="100" height="64" class="d-fill" fill-opacity="0.18"/><text x="280.0" y="97.0" text-anchor="middle" class="d-t">0.20</text><rect x="330" y="60" width="100" height="64" class="d-cell"/><rect x="330" y="60" width="100" height="64" class="d-fill" fill-opacity="0.36"/><text x="380.0" y="97.0" text-anchor="middle" class="d-t">0.40</text><text x="118" y="161.0" text-anchor="end" class="d-t">cat</text><rect x="130" y="124" width="100" height="64" class="d-cell"/><rect x="130" y="124" width="100" height="64" class="d-fill" fill-opacity="0.13"/><text x="180.0" y="161.0" text-anchor="middle" class="d-t">0.14</text><rect x="230" y="124" width="100" height="64" class="d-cell"/><rect x="230" y="124" width="100" height="64" class="d-fill" fill-opacity="0.52"/><text x="280.0" y="161.0" text-anchor="middle" class="d-t">0.58</text><rect x="330" y="124" width="100" height="64" class="d-cell"/><rect x="330" y="124" width="100" height="64" class="d-fill" fill-opacity="0.25"/><text x="380.0" y="161.0" text-anchor="middle" class="d-t">0.28</text><text x="118" y="225.0" text-anchor="end" class="d-t">sat</text><rect x="130" y="188" width="100" height="64" class="d-cell"/><rect x="130" y="188" width="100" height="64" class="d-fill" fill-opacity="0.06"/><text x="180.0" y="225.0" text-anchor="middle" class="d-t">0.07</text><rect x="230" y="188" width="100" height="64" class="d-cell"/><rect x="230" y="188" width="100" height="64" class="d-fill" fill-opacity="0.56"/><text x="280.0" y="225.0" text-anchor="middle" class="d-t">0.62</text><rect x="330" y="188" width="100" height="64" class="d-cell"/><rect x="330" y="188" width="100" height="64" class="d-fill" fill-opacity="0.28"/><text x="380.0" y="225.0" text-anchor="middle" class="d-t">0.31</text><text x="280.0" y="282" text-anchor="middle" class="d-ts">Each row sums to 1. Darker means more attention.</text></svg><div class="figcap">Figure 4.3: Attention weights from the worked example. Read each row as one token's reading list.</div></div>

Read the last row. "sat" puts 62% of its attention on "cat". The verb found its subject.

**Step 5: mix the values.** For "sat":

```
0.07·[1, 0]  +  0.62·[0, 3]  +  0.31·[2, 1]  =  [0.69, 2.17]
```

All three outputs:

| Token | New vector |
|---|---|
| The | [1.20, 0.99] |
| cat | [0.71, 2.01] |
| sat | [0.69, 2.17] |

"sat" started as the value [2, 1]. It now carries a lot of "cat" in it: the vector is context-aware.

### Self, cross and causal attention

The mechanism is fixed. What changes is where Q, K and V come from.

| Variant | Q comes from | K and V come from | Used in |
|---|---|---|---|
| **Self-attention** | The sequence | The same sequence | Encoders, every layer of an LLM |
| **Cross-attention** | One sequence (e.g. decoder) | Another (e.g. encoder output) | Translation, text-conditioned image generation |
| **Causal self-attention** | The sequence | The same sequence, with the future hidden | GPT-style text generation |

**Causal masking.** When generating text, a token must not read tokens that have not been written yet. Before softmax, scores for future positions are set to −∞. Softmax turns those into weight 0.

| Query ↓ / Key → | The | cat | sat | down |
|---|---|---|---|---|
| **The** | ✓ | ✗ | ✗ | ✗ |
| **cat** | ✓ | ✓ | ✗ | ✗ |
| **sat** | ✓ | ✓ | ✓ | ✗ |
| **down** | ✓ | ✓ | ✓ | ✓ |

### Limits to know

* **Order-blind.** Attention treats its input as a bag of vectors. Shuffle the tokens and you get the same outputs, shuffled. Order must be injected separately (positional encoding, in §5).
* **Quadratic cost.** The score grid is *n×n*. Double the context length and the grid grows 4×. A 1,000-token input means a million scores per head per layer. A 100,000-token input means ten billion. Implementations such as FlashAttention avoid storing the grid, but the compute still grows quadratically.
* **Weights are not explanations.** A high weight shows where information flowed. It does not prove why the model made a decision.

### Connecting the dots

| Direction | Section | Link |
|---|---|---|
| ← | §2 RNN and LSTM | Attention removes the sequential bottleneck by giving every token a direct path to every other |
| ← | §3 Tokenization | Tokens become IDs, then embeddings. Attention operates on those vectors, so the choice of tokenizer sets the units attention works with |
| → | §5 The Transformer | One attention layer plus a feed-forward layer, wrapped in residual connections and normalization, is a block. Multi-head means several attention computations in parallel. Positional encoding fixes the order-blindness |
| → | §6 Diffusion | Attention appears inside diffusion models too. Cross-attention is how a text prompt steers image generation |
| → | §7 Agents | The context window is the agent's working memory. Quadratic cost is why it is limited, and why long-term memory and retrieval exist |
| → | §8 Ops | Context length drives latency and cost, which is what LLMOps spends its time managing |

### Try it, then check yourself

Reproduce the worked example:

```python
import numpy as np

def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

Q = np.array([[1, 0], [0, 1], [1, 2]], dtype=float)  # The, cat, sat
K = np.array([[1, 0], [0, 2], [1, 1]], dtype=float)
V = np.array([[1, 0], [0, 3], [2, 1]], dtype=float)

scores  = Q @ K.T
weights = softmax(scores / np.sqrt(K.shape[1]))
output  = weights @ V

print(weights.round(2))
print(output.round(2))
```

Then answer these without looking back:

* What would change if you removed the √d_k, and why does it matter for large *d*?
* Change K for "cat" so that "sat" attends mostly to "The". Predict the new weights, then run it.
* Why does text generation need a causal mask, while a classifier that reads a whole sentence does not?
* Shuffle the input tokens. What happens to the output without positional encoding?
* Why does doubling the context length quadruple the score grid?

---

## 5. The Transformer

### Where this fits

§4 gave us one attention layer. It is powerful, and it is incomplete:

* It is **order-blind**. Shuffle the tokens and the outputs shuffle with them.
* It gives **one view**. Each token gets a single set of weights.
* It only **mixes**. A weighted average adds no new computation to a token.
* It is **shallow**. Language needs many rounds of "gather context, then think".

The Transformer is the set of fixes, assembled into a block you can stack.

### The big picture

Two ideas, repeated:

> **Communicate, then compute.**

* **Attention** is the communicate step. Tokens exchange information.
* **Feed-forward** is the compute step. Each token processes what it just heard, alone.

Two details keep deep stacks trainable: **residual connections** and **layer normalization**.

Stack the block *N* times. Embeddings go in at the bottom. A probability for every vocabulary token comes out at the top.

<div class="fig"><svg viewBox="0 0 760 450" role="img" aria-label="The whole Transformer on the left, one block expanded on the right"><defs><marker id="f51a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f51r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><rect x="25" y="395" width="170" height="34" rx="8" class="d-box"/><text x="110.0" y="417.0" text-anchor="middle" class="d-t">Token IDs</text><rect x="25" y="325" width="170" height="46" rx="8" class="d-box"/><text x="110.0" y="345.0" text-anchor="middle" class="d-t">Embedding</text><text x="110.0" y="362.0" text-anchor="middle" class="d-ts">+ position</text><rect x="25" y="185" width="170" height="110" rx="8" class="d-hi"/><text x="110.0" y="237.0" text-anchor="middle" class="d-t">Transformer block</text><text x="110.0" y="254.0" text-anchor="middle" class="d-ts">repeated × N</text><rect x="25" y="125" width="170" height="34" rx="8" class="d-box"/><text x="110.0" y="147.0" text-anchor="middle" class="d-t">Linear → vocabulary</text><rect x="25" y="70" width="170" height="34" rx="8" class="d-box"/><text x="110.0" y="92.0" text-anchor="middle" class="d-t">Softmax</text><text x="110" y="48" text-anchor="middle" class="d-ts">next-token probabilities</text><line x1="110" y1="393" x2="110" y2="373" class="d-line" marker-end="url(#f51a)"/><line x1="110" y1="323" x2="110" y2="297" class="d-line" marker-end="url(#f51a)"/><line x1="110" y1="183" x2="110" y2="161" class="d-line" marker-end="url(#f51a)"/><line x1="110" y1="123" x2="110" y2="106" class="d-line" marker-end="url(#f51a)"/><line x1="110" y1="68" x2="110" y2="56" class="d-line" marker-end="url(#f51a)"/><line x1="195" y1="185" x2="395" y2="55" class="d-dashl"/><line x1="195" y1="295" x2="395" y2="430" class="d-dashl"/><rect x="395" y="55" width="350" height="375" rx="10" class="d-dash"/><text x="570" y="76" text-anchor="middle" class="d-h">One block, zoomed in</text><text x="520" y="420" text-anchor="middle" class="d-ts">input (n×d)</text><rect x="420" y="335" width="200" height="40" rx="8" class="d-box"/><text x="520.0" y="360.0" text-anchor="middle" class="d-t">Multi-head attention</text><rect x="420" y="265" width="200" height="34" rx="8" class="d-box"/><text x="520.0" y="287.0" text-anchor="middle" class="d-t">Add &amp; Norm</text><rect x="420" y="195" width="200" height="40" rx="8" class="d-box"/><text x="520.0" y="220.0" text-anchor="middle" class="d-t">Feed-forward</text><rect x="420" y="125" width="200" height="34" rx="8" class="d-box"/><text x="520.0" y="147.0" text-anchor="middle" class="d-t">Add &amp; Norm</text><text x="520" y="108" text-anchor="middle" class="d-ts">output (n×d)</text><line x1="520" y1="406" x2="520" y2="377" class="d-line" marker-end="url(#f51a)"/><line x1="520" y1="335" x2="520" y2="301" class="d-line" marker-end="url(#f51a)"/><line x1="520" y1="265" x2="520" y2="237" class="d-line" marker-end="url(#f51a)"/><line x1="520" y1="195" x2="520" y2="161" class="d-line" marker-end="url(#f51a)"/><line x1="520" y1="125" x2="520" y2="114" class="d-line" marker-end="url(#f51a)"/><path d="M520 392 H665 V282 H622" class="d-acc" marker-end="url(#f51r)"/><path d="M520 250 H665 V142 H622" class="d-acc" marker-end="url(#f51r)"/><circle cx="520" cy="392" r="3.5" class="d-dot"/><circle cx="520" cy="250" r="3.5" class="d-dot"/><text x="673" y="340" text-anchor="start" class="d-ts">residual</text><text x="673" y="200" text-anchor="start" class="d-ts">residual</text></svg><div class="figcap">Figure 5.1: The whole model on the left, one block on the right. The accent paths are residual connections.</div></div>

### Positional encoding: telling attention where things are

**The problem.** Attention compares vectors and ignores where they sit. "Dog bites man" and "man bites dog" would look identical.

**The fix.** Add a position vector to each token's embedding before the first block:

```
input = embedding(token) + position_code(position)
```

The original paper builds the position code from sine and cosine waves of different speeds:

```
PE(pos, 2i)   = sin( pos / 10000^(2i/d) )
PE(pos, 2i+1) = cos( pos / 10000^(2i/d) )
```

Think of an odometer. The rightmost digit spins fast. The leftmost spins slowly. Together they give every position a unique reading.

<div class="fig"><svg viewBox="0 0 760 310" role="img" aria-label="Sinusoidal position codes: fast to slow waves"><text x="20" y="22" text-anchor="start" class="d-h">Four slices of the position code (d = 16): fast waves to slow waves</text><line x1="150" y1="70" x2="730" y2="70" class="d-axis"/><polyline points="150.0,70.0 152.9,59.5 155.8,51.5 158.7,48.1 161.6,50.0 164.5,56.8 167.4,66.9 170.3,77.7 173.2,86.6 176.1,91.5 179.0,91.1 181.9,85.5 184.8,76.1 187.7,65.3 190.6,55.5 193.5,49.4 196.4,48.2 199.3,52.4 202.2,60.9 205.1,71.7 208.0,82.0 210.9,89.4 213.8,92.0 216.7,89.3 219.6,81.8 222.5,71.5 225.4,60.8 228.3,52.3 231.2,48.2 234.1,49.4 237.0,55.7 239.9,65.5 242.8,76.3 245.7,85.7 248.6,91.2 251.5,91.5 254.4,86.5 257.3,77.5 260.2,66.7 263.1,56.7 266.0,49.9 268.9,48.1 271.8,51.6 274.7,59.6 277.6,70.2 280.5,80.7 283.4,88.6 286.3,92.0 289.2,89.9 292.1,83.0 295.0,72.9 297.9,62.1 300.8,53.2 303.7,48.5 306.6,49.0 309.5,54.6 312.4,64.0 315.3,74.9 318.2,84.6 321.1,90.7 324.0,91.7 326.9,87.4 329.8,78.9 332.7,68.2 335.6,57.9 338.5,50.6 341.4,48.0 344.3,50.8 347.2,58.4 350.1,68.7 353.0,79.4 355.9,87.8 358.8,91.8 361.7,90.5 364.6,84.2 367.5,74.4 370.4,63.5 373.3,54.2 376.2,48.8 379.1,48.6 382.0,53.6 384.9,62.6 387.8,73.5 390.7,83.5 393.6,90.2 396.5,91.9 399.4,88.3 402.3,80.2 405.2,69.6 408.1,59.1 411.0,51.3 413.9,48.0 416.8,50.2 419.7,57.1 422.6,67.3 425.5,78.1 428.4,86.9 431.3,91.6 434.2,91.0 437.1,85.2 440.0,75.8 442.9,64.9 445.8,55.3 448.7,49.2 451.6,48.3 454.5,52.7 457.4,61.3 460.3,72.0 463.2,82.3 466.1,89.5 469.0,92.0 471.9,89.1 474.8,81.5 477.7,71.1 480.6,60.4 483.5,52.1 486.4,48.2 489.3,49.6 492.2,56.0 495.1,65.8 498.0,76.7 500.9,85.9 503.8,91.3 506.7,91.4 509.6,86.3 512.5,77.2 515.4,66.3 518.3,56.4 521.2,49.8 524.1,48.1 527.0,51.8 529.9,60.0 532.8,70.6 535.7,81.1 538.6,88.8 541.5,92.0 544.4,89.8 547.3,82.7 550.2,72.5 553.1,61.7 556.0,53.0 558.9,48.4 561.8,49.1 564.7,54.9 567.6,64.4 570.5,75.3 573.4,84.9 576.3,90.8 579.2,91.7 582.1,87.2 585.0,78.5 587.9,67.8 590.8,57.5 593.7,50.4 596.6,48.0 599.5,51.0 602.4,58.7 605.3,69.1 608.2,79.8 611.1,88.0 614.0,91.9 616.9,90.4 619.8,83.9 622.7,74.0 625.6,63.1 628.5,53.9 631.4,48.7 634.3,48.7 637.2,53.9 640.1,63.0 643.0,73.9 645.9,83.8 648.8,90.3 651.7,91.9 654.6,88.1 657.5,79.9 660.4,69.2 663.3,58.8 666.2,51.1 669.1,48.0 672.0,50.3 674.9,57.5 677.8,67.7 680.7,78.4 683.6,87.1 686.5,91.7 689.4,90.9 692.3,85.0 695.2,75.4 698.1,64.5 701.0,55.0 703.9,49.1 706.8,48.4 709.7,52.9 712.6,61.6 715.5,72.4 718.4,82.6 721.3,89.7 724.2,92.0 727.1,88.9 730.0,81.1" class="d-curve"/><text x="20" y="68" text-anchor="start" class="d-t">dim 0</text><text x="20" y="84" text-anchor="start" class="d-ts">period ≈ 6 tokens</text><line x1="150" y1="130" x2="730" y2="130" class="d-axis"/><polyline points="150.0,130.0 152.9,126.5 155.8,123.2 158.7,120.0 161.6,117.0 164.5,114.4 167.4,112.1 170.3,110.3 173.2,109.0 176.1,108.2 179.0,108.0 181.9,108.3 184.8,109.2 187.7,110.5 190.6,112.4 193.5,114.7 196.4,117.4 199.3,120.4 202.2,123.6 205.1,127.0 208.0,130.5 210.9,133.9 213.8,137.3 216.7,140.5 219.6,143.4 222.5,146.0 225.4,148.1 228.3,149.9 231.2,151.1 234.1,151.8 237.0,152.0 239.9,151.6 242.8,150.7 245.7,149.2 248.6,147.3 251.5,145.0 254.4,142.3 257.3,139.2 260.2,136.0 263.1,132.6 266.0,129.1 268.9,125.6 271.8,122.3 274.7,119.2 277.6,116.3 280.5,113.7 283.4,111.6 286.3,109.9 289.2,108.8 292.1,108.1 295.0,108.0 297.9,108.5 300.8,109.5 303.7,111.0 306.6,113.0 309.5,115.4 312.4,118.1 315.3,121.2 318.2,124.5 321.1,127.9 324.0,131.4 326.9,134.8 329.8,138.1 332.7,141.2 335.6,144.1 338.5,146.6 341.4,148.6 344.3,150.2 347.2,151.3 350.1,151.9 353.0,151.9 355.9,151.4 358.8,150.4 361.7,148.8 364.6,146.8 367.5,144.3 370.4,141.5 373.3,138.4 376.2,135.1 379.1,131.7 382.0,128.2 384.9,124.8 387.8,121.5 390.7,118.4 393.6,115.6 396.5,113.1 399.4,111.1 402.3,109.6 405.2,108.5 408.1,108.0 411.0,108.1 413.9,108.7 416.8,109.8 419.7,111.4 422.6,113.5 425.5,116.0 428.4,118.9 431.3,122.0 434.2,125.4 437.1,128.8 440.0,132.3 442.9,135.7 445.8,139.0 448.7,142.0 451.6,144.8 454.5,147.2 457.4,149.1 460.3,150.6 463.2,151.6 466.1,152.0 469.0,151.9 471.9,151.2 474.8,150.0 477.7,148.3 480.6,146.2 483.5,143.6 486.4,140.7 489.3,137.5 492.2,134.2 495.1,130.7 498.0,127.3 500.9,123.9 503.8,120.6 506.7,117.6 509.6,114.9 512.5,112.6 515.4,110.7 518.3,109.3 521.2,108.4 524.1,108.0 527.0,108.2 529.9,108.9 532.8,110.2 535.7,112.0 538.6,114.2 541.5,116.8 544.4,119.7 547.3,122.9 550.2,126.2 553.1,129.7 556.0,133.2 558.9,136.6 561.8,139.8 564.7,142.8 567.6,145.4 570.5,147.7 573.4,149.5 576.3,150.9 579.2,151.7 582.1,152.0 585.0,151.7 587.9,150.9 590.8,149.6 593.7,147.8 596.6,145.5 599.5,142.9 602.4,139.9 605.3,136.7 608.2,133.3 611.1,129.8 614.0,126.4 616.9,123.0 619.8,119.8 622.7,116.9 625.6,114.2 628.5,112.0 631.4,110.3 634.3,109.0 637.2,108.2 640.1,108.0 643.0,108.3 645.9,109.2 648.8,110.6 651.7,112.5 654.6,114.8 657.5,117.5 660.4,120.5 663.3,123.7 666.2,127.1 669.1,130.6 672.0,134.1 674.9,137.4 677.8,140.6 680.7,143.5 683.6,146.1 686.5,148.2 689.4,149.9 692.3,151.2 695.2,151.8 698.1,152.0 701.0,151.6 703.9,150.6 706.8,149.2 709.7,147.2 712.6,144.9 715.5,142.1 718.4,139.1 721.3,135.8 724.2,132.4 727.1,128.9 730.0,125.5" class="d-curve"/><text x="20" y="128" text-anchor="start" class="d-t">dim 2</text><text x="20" y="144" text-anchor="start" class="d-ts">period ≈ 20 tokens</text><line x1="150" y1="190" x2="730" y2="190" class="d-axis"/><polyline points="150.0,190.0 152.9,188.9 155.8,187.8 158.7,186.7 161.6,185.6 164.5,184.6 167.4,183.5 170.3,182.5 173.2,181.4 176.1,180.4 179.0,179.5 181.9,178.5 184.8,177.6 187.7,176.7 190.6,175.8 193.5,175.0 196.4,174.2 199.3,173.5 202.2,172.8 205.1,172.1 208.0,171.5 210.9,170.9 213.8,170.4 216.7,169.9 219.6,169.5 222.5,169.1 225.4,168.8 228.3,168.5 231.2,168.3 234.1,168.2 237.0,168.1 239.9,168.0 242.8,168.0 245.7,168.1 248.6,168.2 251.5,168.4 254.4,168.6 257.3,168.9 260.2,169.2 263.1,169.6 266.0,170.0 268.9,170.5 271.8,171.0 274.7,171.6 277.6,172.2 280.5,172.9 283.4,173.6 286.3,174.3 289.2,175.1 292.1,176.0 295.0,176.8 297.9,177.7 300.8,178.7 303.7,179.6 306.6,180.6 309.5,181.6 312.4,182.6 315.3,183.7 318.2,184.7 321.1,185.8 324.0,186.9 326.9,188.0 329.8,189.1 332.7,190.2 335.6,191.3 338.5,192.4 341.4,193.5 344.3,194.6 347.2,195.6 350.1,196.7 353.0,197.7 355.9,198.7 358.8,199.7 361.7,200.7 364.6,201.7 367.5,202.6 370.4,203.5 373.3,204.3 376.2,205.1 379.1,205.9 382.0,206.6 384.9,207.3 387.8,208.0 390.7,208.6 393.6,209.2 396.5,209.7 399.4,210.2 402.3,210.6 405.2,210.9 408.1,211.2 411.0,211.5 413.9,211.7 416.8,211.9 419.7,212.0 422.6,212.0 425.5,212.0 428.4,211.9 431.3,211.8 434.2,211.6 437.1,211.4 440.0,211.1 442.9,210.8 445.8,210.4 448.7,209.9 451.6,209.4 454.5,208.9 457.4,208.3 460.3,207.7 463.2,207.0 466.1,206.3 469.0,205.5 471.9,204.7 474.8,203.9 477.7,203.0 480.6,202.1 483.5,201.2 486.4,200.2 489.3,199.2 492.2,198.2 495.1,197.2 498.0,196.1 500.9,195.1 503.8,194.0 506.7,192.9 509.6,191.8 512.5,190.7 515.4,189.6 518.3,188.5 521.2,187.4 524.1,186.3 527.0,185.3 529.9,184.2 532.8,183.1 535.7,182.1 538.6,181.1 541.5,180.1 544.4,179.1 547.3,178.2 550.2,177.3 553.1,176.4 556.0,175.5 558.9,174.7 561.8,174.0 564.7,173.2 567.6,172.5 570.5,171.9 573.4,171.3 576.3,170.7 579.2,170.2 582.1,169.8 585.0,169.4 587.9,169.0 590.8,168.7 593.7,168.5 596.6,168.3 599.5,168.1 602.4,168.0 605.3,168.0 608.2,168.0 611.1,168.1 614.0,168.2 616.9,168.4 619.8,168.7 622.7,169.0 625.6,169.3 628.5,169.7 631.4,170.2 634.3,170.7 637.2,171.2 640.1,171.8 643.0,172.4 645.9,173.1 648.8,173.8 651.7,174.6 654.6,175.4 657.5,176.3 660.4,177.1 663.3,178.0 666.2,179.0 669.1,179.9 672.0,180.9 674.9,181.9 677.8,183.0 680.7,184.0 683.6,185.1 686.5,186.2 689.4,187.3 692.3,188.4 695.2,189.5 698.1,190.6 701.0,191.7 703.9,192.7 706.8,193.8 709.7,194.9 712.6,196.0 715.5,197.0 718.4,198.1 721.3,199.1 724.2,200.1 727.1,201.0 730.0,202.0" class="d-curve"/><text x="20" y="188" text-anchor="start" class="d-t">dim 4</text><text x="20" y="204" text-anchor="start" class="d-ts">period ≈ 63 tokens</text><line x1="150" y1="250" x2="730" y2="250" class="d-axis"/><polyline points="150.0,250.0 152.9,249.7 155.8,249.3 158.7,249.0 161.6,248.6 164.5,248.3 167.4,247.9 170.3,247.6 173.2,247.2 176.1,246.9 179.0,246.5 181.9,246.2 184.8,245.9 187.7,245.5 190.6,245.2 193.5,244.8 196.4,244.5 199.3,244.2 202.2,243.8 205.1,243.5 208.0,243.2 210.9,242.8 213.8,242.5 216.7,242.2 219.6,241.9 222.5,241.5 225.4,241.2 228.3,240.9 231.2,240.6 234.1,240.3 237.0,240.0 239.9,239.6 242.8,239.3 245.7,239.0 248.6,238.7 251.5,238.4 254.4,238.1 257.3,237.9 260.2,237.6 263.1,237.3 266.0,237.0 268.9,236.7 271.8,236.4 274.7,236.2 277.6,235.9 280.5,235.6 283.4,235.4 286.3,235.1 289.2,234.9 292.1,234.6 295.0,234.4 297.9,234.1 300.8,233.9 303.7,233.6 306.6,233.4 309.5,233.2 312.4,233.0 315.3,232.7 318.2,232.5 321.1,232.3 324.0,232.1 326.9,231.9 329.8,231.7 332.7,231.5 335.6,231.3 338.5,231.2 341.4,231.0 344.3,230.8 347.2,230.6 350.1,230.5 353.0,230.3 355.9,230.2 358.8,230.0 361.7,229.9 364.6,229.7 367.5,229.6 370.4,229.5 373.3,229.4 376.2,229.2 379.1,229.1 382.0,229.0 384.9,228.9 387.8,228.8 390.7,228.7 393.6,228.6 396.5,228.6 399.4,228.5 402.3,228.4 405.2,228.4 408.1,228.3 411.0,228.2 413.9,228.2 416.8,228.1 419.7,228.1 422.6,228.1 425.5,228.1 428.4,228.0 431.3,228.0 434.2,228.0 437.1,228.0 440.0,228.0 442.9,228.0 445.8,228.0 448.7,228.0 451.6,228.1 454.5,228.1 457.4,228.1 460.3,228.2 463.2,228.2 466.1,228.3 469.0,228.3 471.9,228.4 474.8,228.4 477.7,228.5 480.6,228.6 483.5,228.7 486.4,228.8 489.3,228.9 492.2,229.0 495.1,229.1 498.0,229.2 500.9,229.3 503.8,229.4 506.7,229.5 509.6,229.7 512.5,229.8 515.4,229.9 518.3,230.1 521.2,230.2 524.1,230.4 527.0,230.5 529.9,230.7 532.8,230.9 535.7,231.0 538.6,231.2 541.5,231.4 544.4,231.6 547.3,231.8 550.2,232.0 553.1,232.2 556.0,232.4 558.9,232.6 561.8,232.8 564.7,233.0 567.6,233.3 570.5,233.5 573.4,233.7 576.3,234.0 579.2,234.2 582.1,234.4 585.0,234.7 587.9,234.9 590.8,235.2 593.7,235.5 596.6,235.7 599.5,236.0 602.4,236.3 605.3,236.5 608.2,236.8 611.1,237.1 614.0,237.4 616.9,237.7 619.8,237.9 622.7,238.2 625.6,238.5 628.5,238.8 631.4,239.1 634.3,239.4 637.2,239.7 640.1,240.0 643.0,240.4 645.9,240.7 648.8,241.0 651.7,241.3 654.6,241.6 657.5,242.0 660.4,242.3 663.3,242.6 666.2,242.9 669.1,243.3 672.0,243.6 674.9,243.9 677.8,244.3 680.7,244.6 683.6,244.9 686.5,245.3 689.4,245.6 692.3,246.0 695.2,246.3 698.1,246.6 701.0,247.0 703.9,247.3 706.8,247.7 709.7,248.0 712.6,248.4 715.5,248.7 718.4,249.1 721.3,249.4 724.2,249.8 727.1,250.1 730.0,250.5" class="d-curve"/><text x="20" y="248" text-anchor="start" class="d-t">dim 6</text><text x="20" y="264" text-anchor="start" class="d-ts">period ≈ 199 tokens</text><text x="150.0" y="296" text-anchor="middle" class="d-ts">0</text><text x="295.0" y="296" text-anchor="middle" class="d-ts">25</text><text x="440.0" y="296" text-anchor="middle" class="d-ts">50</text><text x="585.0" y="296" text-anchor="middle" class="d-ts">75</text><text x="730.0" y="296" text-anchor="middle" class="d-ts">100</text><text x="130" y="296" text-anchor="end" class="d-ts">position</text></svg><div class="figcap">Figure 5.3: Position codes are waves of different speeds. Each position gets a distinct combination.</div></div>

**Worked example** with *d* = 4. Dimensions 0 and 1 are a fast sine/cosine pair. Dimensions 2 and 3 are a slow pair.

| Position | dim 0 | dim 1 | dim 2 | dim 3 |
|---|---|---|---|---|
| 0 | 0.000 | 1.000 | 0.000 | 1.000 |
| 1 | 0.841 | 0.540 | 0.010 | 1.000 |
| 2 | 0.909 | -0.416 | 0.020 | 1.000 |
| 3 | 0.141 | -0.990 | 0.030 | 1.000 |

Say "cat" has the embedding [0.2, -0.1, 0.4, 0.3] and sits at position 1. The block receives:

```
[0.2, -0.1, 0.4, 0.3] + [0.841, 0.540, 0.010, 1.000] = [1.041, 0.440, 0.410, 1.300]
```

**Why waves?** The values stay bounded. Every position gets a distinct pattern. And the code for position *p + k* is a fixed rotation of the code for position *p*, so "three tokens back" is easy to learn.

**Variants.** GPT-2 learns the position vectors as ordinary parameters. Many recent LLMs skip adding and instead rotate the queries and keys by position (RoPE).

### Multi-head attention: several views at once

**The problem.** One attention head produces one weighted average per token. A token may need several kinds of information at once: who its subject is, what sits next to it, what it refers to.

**The fix.** Split the work into *h* heads. Each head has its own `W_Q`, `W_K`, `W_V`, and works in a smaller space of size `d_k = d / h`. Run them in parallel, concatenate the results, and mix with one more matrix, `W_O`.

<div class="fig"><svg viewBox="0 0 780 345" role="img" aria-label="Multi-head attention: several heads in parallel, concatenated and mixed"><defs><marker id="f52a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="10" y="127" width="90" height="60" rx="8" class="d-box"/><text x="55.0" y="154.0" text-anchor="middle" class="d-t">X</text><text x="55.0" y="171.0" text-anchor="middle" class="d-ts">n×d</text><rect x="170" y="20" width="220" height="54" rx="8" class="d-box"/><text x="280.0" y="44.0" text-anchor="middle" class="d-t">Head 1</text><text x="280.0" y="61.0" text-anchor="middle" class="d-ts">own W_Q, W_K, W_V → n×d_k</text><rect x="170" y="100" width="220" height="54" rx="8" class="d-box"/><text x="280.0" y="124.0" text-anchor="middle" class="d-t">Head 2</text><text x="280.0" y="141.0" text-anchor="middle" class="d-ts">own W_Q, W_K, W_V → n×d_k</text><rect x="170" y="240" width="220" height="54" rx="8" class="d-box"/><text x="280.0" y="264.0" text-anchor="middle" class="d-t">Head h</text><text x="280.0" y="281.0" text-anchor="middle" class="d-ts">own W_Q, W_K, W_V → n×d_k</text><circle cx="280" cy="188" r="2.6" class="d-head"/><circle cx="280" cy="199" r="2.6" class="d-head"/><circle cx="280" cy="210" r="2.6" class="d-head"/><rect x="450" y="117" width="100" height="80" rx="8" class="d-box"/><text x="500.0" y="154.0" text-anchor="middle" class="d-t">Concat</text><text x="500.0" y="171.0" text-anchor="middle" class="d-ts">n×(h·d_k) = n×d</text><rect x="590" y="137" width="80" height="40" rx="8" class="d-box"/><text x="630.0" y="162.0" text-anchor="middle" class="d-t">×W_O</text><rect x="700" y="127" width="70" height="60" rx="8" class="d-hi"/><text x="735.0" y="154.0" text-anchor="middle" class="d-t">Output</text><text x="735.0" y="171.0" text-anchor="middle" class="d-ts">n×d</text><line x1="100" y1="157" x2="170" y2="47" class="d-line" marker-end="url(#f52a)"/><line x1="390" y1="47" x2="450" y2="135" class="d-line" marker-end="url(#f52a)"/><line x1="100" y1="157" x2="170" y2="127" class="d-line" marker-end="url(#f52a)"/><line x1="390" y1="127" x2="450" y2="157" class="d-line" marker-end="url(#f52a)"/><line x1="100" y1="157" x2="170" y2="267" class="d-line" marker-end="url(#f52a)"/><line x1="390" y1="267" x2="450" y2="180" class="d-line" marker-end="url(#f52a)"/><line x1="550" y1="157" x2="590" y2="157" class="d-line" marker-end="url(#f52a)"/><line x1="670" y1="157" x2="700" y2="157" class="d-line" marker-end="url(#f52a)"/><text x="390" y="320" text-anchor="middle" class="d-ts">Each head attends in its own smaller subspace (d_k = d / h). Concatenate, then W_O mixes the heads back to d.</text></svg><div class="figcap">Figure 5.2: Multi-head attention. The same mechanism as §4, run h times in parallel on smaller slices.</div></div>

**Numbers.** In the original base model, *d* = 512 and *h* = 8, so each head has `d_k` = 64. Eight heads of width 64 cost about the same as one head of width 512. You get several views for roughly the price of one.

**A caution.** Some heads learn recognizable jobs, such as attending to the previous token. Many are hard to interpret, and some are redundant. Do not expect a clean "this head does grammar" story.

### Feed-forward, residuals and layer norm

**Feed-forward network (FFN).** Two linear layers with a nonlinearity between them. The first expands each token's vector from *d* to *4d* numbers. The second shrinks it back.

* It runs on each token **separately**, with the same weights at every position.
* Attention moves information *between* tokens. The FFN transforms each token's vector *itself*.
* It holds about two thirds of a block's parameters (see the count below).
* Research suggests much of a model's factual recall lives here. Treat that as a working interpretation, not a settled fact.

**Residual connection.** Each sublayer does not replace its input. It adds a correction to it:

```
output = x + Sublayer(x)
```

The gradient has a direct path straight through the stack. This is why networks dozens of layers deep can train.

**Layer normalization.** Rescale each token's vector so its *d* numbers have mean 0 and standard deviation 1. Then apply a learned scale and shift. It keeps activations in a stable range from layer to layer.

Example. Take the vector [1, 2, 3, 4]. Its mean is 2.5 and its standard deviation is 1.118.

```
([1, 2, 3, 4] - 2.5) / 1.118  =  [-1.342, -0.447, 0.447, 1.342]
```

**Order of the parts.** The original paper normalizes *after* each sublayer (post-norm, as drawn above). Most modern LLMs normalize *before* it (pre-norm). Same parts, different order, and it trains more stably when deep.

### Three families: encoder, decoder, or both

The block is the same. What differs is the attention and the wiring.

| Family | Attention | Examples | Good at |
|---|---|---|---|
| **Encoder-only** | Bidirectional self-attention. Every token sees all others | BERT | Understanding: classification, search, embeddings |
| **Decoder-only** | Causal self-attention. Tokens see only the past | GPT family, Llama | Generation: chat, code, agents |
| **Encoder-decoder** | Encoder bidirectional. Decoder causal, plus cross-attention to the encoder | Original Transformer, T5 | Translation, summarization |

A decoder block has three sublayers: masked self-attention, then cross-attention (only in encoder-decoder models), then the feed-forward network. Each is wrapped in a residual connection and a norm.

Most current LLMs are **decoder-only**. When later sections say "the LLM", this is what they mean.

### Training versus generation

**Training** is parallel. Feed in a whole sequence. The causal mask stops each position from seeing the future. Every position predicts the token that follows it, so one pass yields *n* lessons.

The loss is cross-entropy. If the model gave the correct next token probability 0.25, the loss for that position is -ln(0.25) ≈ 1.39. A confident correct answer costs close to 0.

**Generation** is sequential. The model cannot write token 5 before token 4 exists.

<div class="fig"><svg viewBox="0 0 800 215" role="img" aria-label="Generation loop: model, probabilities, choose a token, append, repeat"><defs><marker id="f54a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f54r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><rect x="10" y="40" width="125" height="56" rx="8" class="d-box"/><text x="72.5" y="65.0" text-anchor="middle" class="d-t">Prompt</text><text x="72.5" y="82.0" text-anchor="middle" class="d-ts">token IDs</text><line x1="137" y1="68" x2="162" y2="68" class="d-line" marker-end="url(#f54a)"/><rect x="165" y="40" width="125" height="56" rx="8" class="d-hi"/><text x="227.5" y="65.0" text-anchor="middle" class="d-t">Transformer</text><text x="227.5" y="82.0" text-anchor="middle" class="d-ts">one forward pass</text><line x1="292" y1="68" x2="317" y2="68" class="d-line" marker-end="url(#f54a)"/><rect x="320" y="40" width="125" height="56" rx="8" class="d-box"/><text x="382.5" y="65.0" text-anchor="middle" class="d-t">Probabilities</text><text x="382.5" y="82.0" text-anchor="middle" class="d-ts">over the vocabulary</text><line x1="447" y1="68" x2="472" y2="68" class="d-line" marker-end="url(#f54a)"/><rect x="475" y="40" width="125" height="56" rx="8" class="d-box"/><text x="537.5" y="65.0" text-anchor="middle" class="d-t">Choose a token</text><text x="537.5" y="82.0" text-anchor="middle" class="d-ts">argmax or sample</text><line x1="602" y1="68" x2="627" y2="68" class="d-line" marker-end="url(#f54a)"/><rect x="630" y="40" width="125" height="56" rx="8" class="d-box"/><text x="692.5" y="65.0" text-anchor="middle" class="d-t">Append</text><text x="692.5" y="82.0" text-anchor="middle" class="d-ts">to the input</text><path d="M692 98 V165 H227 V100" class="d-acc" marker-end="url(#f54r)"/><text x="460" y="188" text-anchor="middle" class="d-ts">repeat until an end-of-text token or a length limit</text></svg><div class="figcap">Figure 5.4: Generation is a loop. Each pass produces one token, which becomes part of the next input.</div></div>

Parallelism lives *inside* one forward pass, not across passes.

**KV cache.** In a given pass, the keys and values of earlier tokens do not change. So they are stored. Each new step computes only the new token's query, key and value, and reuses the cache for the rest. This makes generation fast, and it makes memory the bottleneck: the cache grows with every token.

### A sanity check: counting parameters

Per block, ignoring biases and norms:

| Part | Formula | *d* = 512 (original base model) |
|---|---|---|
| `W_Q`, `W_K`, `W_V`, `W_O` | 4*d*² | 1,048,576 |
| Feed-forward (*d* → 4*d* → *d*) | 8*d*² | 2,097,152 |
| **One block** | **12*d*²** | **3,145,728** |

Now test the formula on a real model. GPT-2 small has *d* = 768, 12 blocks, a vocabulary of 50,257 and a context of 1,024:

```
blocks:      12 x 12 x 768²  =  84,934,656
token embed: 50,257 x 768    =  38,597,376
positions:   1,024 x 768     =     786,432
total                        = 124,318,464
```

The quoted size of GPT-2 small is about 124 million. The formula lands on it, and the small remainder is biases and norms. The output layer reuses the embedding matrix, so it adds nothing.

Two things to notice. First, the embedding table from §3 is almost a third of this model, so vocabulary size is a real cost. Second, parameter count times bytes per parameter gives the memory needed just to hold the weights. At 2 bytes each (fp16), that is about 250 MB here.

### Connecting the dots

| Direction | Section | Link |
|---|---|---|
| ← | §2 RNN and LSTM | Training is parallel across positions, which the RNN could not do. Generation is still one token at a time |
| ← | §3 Tokenization | The embedding table is the first layer and the output layer's twin. Vocabulary size sets both |
| ← | §4 Attention | Multi-head attention is §4 run *h* times. The causal mask from §4 is what makes decoder-only generation work |
| → | §6 Diffusion | Modern diffusion models use attention layers inside the denoiser, and some use Transformer blocks throughout |
| → | §7 Agents | A decoder-only LLM is the agent's brain. Its generation loop is the inner step of the agent loop |
| → | §8 Ops | Weight memory, KV-cache memory and tokens per request are the quantities LLMOps budgets |

### Try it, then check yourself

```python
import numpy as np

def positional_encoding(n, d):
    pos = np.arange(n)[:, None]
    i = np.arange(0, d, 2)[None, :]
    angle = pos / (10000 ** (i / d))
    pe = np.zeros((n, d))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe

print(positional_encoding(4, 4).round(3))

x = np.array([1., 2., 3., 4.])
print(((x - x.mean()) / x.std()).round(3))

d, L, V, ctx = 768, 12, 50257, 1024
print(12 * L * d**2 + V * d + ctx * d)
```

Then answer without looking back:

* Why not add the position as a single number (0, 1, 2, ...) to the embedding?
* With *d* = 1024 and *h* = 16, what is `d_k`? What does one head's attention matrix look like?
* Why can training use all *n* positions in one pass, but generation cannot produce *n* tokens in one pass?
* What breaks if you remove the residual connections from a 48-layer stack?
* Estimate the parameters for *d* = 1024, 24 blocks, vocabulary 50,257 and context 1,024. (About 354 million. Compare with GPT-2 medium.)

---

## 6. Diffusion Models

Diffusion is not a Transformer. It is a generative model that learns to denoise.

* **Forward process:** gradually add noise to an image until it is pure static.
* **Reverse process:** train a network (often a U-Net) to predict and subtract the noise, step by step.

**Key contrast:** autoregressive Transformers predict the next token. Diffusion predicts the noise to remove.

Mostly used for image, audio, and video generation.

---

## 7. Agents

### Where this fits

Everything so far builds one thing: a model that reads text and writes the next token (§5). On its own, that is a talker. It cannot look anything up, run code or change anything in the world.

An **agent** is what you get when you place that model inside a program that lets it act, and loops until a job is done.

Anthropic's guide *Building effective agents* draws the line this way. A **workflow** is a system where LLMs and tools are orchestrated through predefined code paths. An **agent** is a system where the LLM dynamically directs its own process and tool use. This section follows that definition.

The LLM is the CPU. Memory and tools are the RAM and the peripherals.

### From model to agent

There is a spectrum, and most useful systems sit in the middle.

| | Single call | Workflow | Agent |
|---|---|---|---|
| **Who decides the steps** | You: there is one step | Your code | The model |
| **Predictability** | High | High | Lower |
| **Cost and latency** | Lowest | Moderate, bounded | Highest, and variable |
| **Use it when** | One prompt can do it, perhaps with retrieval or examples | The steps are known in advance | The steps cannot be predicted and flexibility matters |

The practical rule from the same guide: find the simplest solution that works, and add autonomy only when you need it. Agents buy flexibility and pay for it in cost, latency and risk.

### The loop

<div class="fig"><svg viewBox="0 0 820 262" role="img" aria-label="The agent loop: context, LLM call, decision, tool run, observation, final answer"><defs><marker id="f71a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f71r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><g transform="translate(0,-60)"><text x="570" y="92" text-anchor="middle" class="d-ts">The model never runs anything. The surrounding program does.</text><rect x="10" y="130" width="110" height="56" rx="8" class="d-box"/><text x="65.0" y="155.0" text-anchor="middle" class="d-t">Goal</text><text x="65.0" y="172.0" text-anchor="middle" class="d-ts">+ tool list</text><rect x="170" y="130" width="130" height="56" rx="8" class="d-box"/><text x="235.0" y="155.0" text-anchor="middle" class="d-t">Context</text><text x="235.0" y="172.0" text-anchor="middle" class="d-ts">the transcript so far</text><rect x="350" y="130" width="120" height="56" rx="8" class="d-hi"/><text x="410.0" y="155.0" text-anchor="middle" class="d-t">LLM call</text><text x="410.0" y="172.0" text-anchor="middle" class="d-ts">inner loop of §5</text><line x1="122" y1="158" x2="167" y2="158" class="d-line" marker-end="url(#f71a)"/><line x1="302" y1="158" x2="347" y2="158" class="d-line" marker-end="url(#f71a)"/><line x1="472" y1="158" x2="497" y2="158" class="d-line" marker-end="url(#f71a)"/><polygon points="570,108 640,158 570,208 500,158" class="d-box"/><text x="570" y="155" text-anchor="middle" class="d-t">tool call</text><text x="570" y="171" text-anchor="middle" class="d-ts">or answer?</text><line x1="642" y1="158" x2="688" y2="158" class="d-line" marker-end="url(#f71a)"/><text x="665" y="148" text-anchor="middle" class="d-ts">answer</text><rect x="690" y="130" width="120" height="56" rx="8" class="d-hi"/><text x="750.0" y="155.0" text-anchor="middle" class="d-t">Final answer</text><text x="750.0" y="172.0" text-anchor="middle" class="d-ts">to the user</text><line x1="570" y1="210" x2="570" y2="248" class="d-line" marker-end="url(#f71a)"/><text x="580" y="234" text-anchor="start" class="d-ts">tool call</text><rect x="515" y="250" width="110" height="44" rx="8" class="d-box"/><text x="570.0" y="269.0" text-anchor="middle" class="d-t">Run the tool</text><text x="570.0" y="286.0" text-anchor="middle" class="d-ts">by the harness</text><path d="M513 272 H235 V188" class="d-acc" marker-end="url(#f71r)"/><text x="374" y="264" text-anchor="middle" class="d-ts">observation appended to the context</text><text x="410" y="314" text-anchor="middle" class="d-ts">repeat until the model answers, or a step budget runs out</text></g></svg><div class="figcap">Figure 7.1: The agent loop. The language model is one box in a program. The program runs the tools and feeds the results back.</div></div>

Read the figure as a program, not a model:

1. The **context** holds the goal, the tool list, and everything that has happened so far.
2. The model is called. It does its own token-by-token loop from §5 and returns either a **tool call** or a **final answer**.
3. If it is a tool call, the surrounding program (the **harness**) runs it. The result, called an **observation**, is appended to the context.
4. Go back to step 2. Stop when the model answers, or when a step budget runs out.

Compare this with §2. An RNN carried a hidden state from step to step. An agent loop does the same at the level of the whole system. The state passed forward is the transcript so far. The difference is that this state is readable text, and it grows.

### Tools

**How a tool call actually works.** The model sees tool definitions as text: a name, a description, and a schema for the arguments.

```json
{
  "name": "search",
  "description": "Look up a fact on the web. Returns a short text snippet.",
  "input_schema": {
    "type": "object",
    "properties": { "query": { "type": "string" } },
    "required": ["query"]
  }
}
```

To use a tool, the model writes a structured block instead of prose, marked by special tokens (§3). The harness spots the block, checks the arguments, runs the function and returns the result as a new message. **The model only ever produces text.** Everything else is ordinary code.

Tools can be anything with an interface: a search engine, a calculator, a database, a code interpreter, another model. An image generator (§6) is just another tool to an agent.

**A worked trace.** Goal: *How many years separate the Statue of Liberty's dedication from the Eiffel Tower's completion?*

| Step | The model outputs | The tool returns |
|---|---|---|
| 1 | `search("Eiffel Tower completion year")` | 1889 |
| 2 | `search("Statue of Liberty dedication year")` | 1886 |
| 3 | `subtract(1889, 1886)` | 3 |
| 4 | Final answer: "3 years" | |

The old format for this was called **ReAct** (Yao et al., 2022): the model alternates a short *thought* with an *action*, then reads the *observation*. Modern APIs make the action a structured call, but the shape is the same.

**What the loop costs.** Every step re-sends the whole history. Suppose a run starts with 2,000 tokens and each step adds 500 tokens of observation.

| Step | Tokens read in this step | Total read so far |
|---|---|---|
| 1 | 2,000 | 2,000 |
| 5 | 4,000 | 15,000 |
| 10 | 6,500 | 42,500 |

The final context is 6,500 tokens. The run read 42,500 in total, about 6.5 times more. Cost grows roughly with the *square* of the number of steps, the same shape as attention in §4. Many providers cache the repeated prefix at a lower price, which softens this. It does not remove it.

**Connecting to tools without custom code: MCP.** Every agent needs adapters for every tool. With *N* agent applications and *M* tools, that is *N × M* integrations: 5 applications and 20 tools means 100 adapters.

The **Model Context Protocol (MCP)** is an open standard that fixes this. A tool is wrapped once as an MCP *server*. Any MCP-capable application, the *client*, can use it. Now it is *N + M*: 25 adapters. MCP servers expose tools, data resources and prompt templates.

MCP began at Anthropic in 2024. In December 2025 it was donated to the Agentic AI Foundation, a fund under the Linux Foundation, alongside Block's goose and OpenAI's AGENTS.md. Details of the ecosystem move quickly, so treat the protocol's governance as the durable fact and check the current spec before building.

### Memory and retrieval

Memory takes several forms.

| Kind | Lives in | Lasts | Example |
|---|---|---|---|
| **Working** | The context window | One run | The transcript so far |
| **Retrieved long-term** | A vector store or database | Permanent | Documents, past conversations |
| **Instructions** | Files and the system prompt | Permanent | Project rules, tool guidance, an AGENTS.md file |
| **Notes** | Files the agent writes itself | Across context resets | A plan, a progress log |

Recall §2: an RNN's memory was a hidden state. It was fixed in size and unreadable. An agent's memory is **text**, so it can be read, searched, edited and audited.

**RAG: retrieval-augmented generation.**

<div class="fig"><svg viewBox="0 0 820 300" role="img" aria-label="Retrieval-augmented generation: an offline indexing lane and an online question lane"><defs><marker id="f72a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f72d" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><text x="20" y="26" text-anchor="start" class="d-h">Offline: build the index once</text><rect x="20" y="40" width="120" height="50" rx="8" class="d-box"/><text x="80.0" y="62.0" text-anchor="middle" class="d-t">Documents</text><text x="80.0" y="79.0" text-anchor="middle" class="d-ts">files, pages</text><line x1="142" y1="65" x2="187" y2="65" class="d-line" marker-end="url(#f72a)"/><rect x="190" y="40" width="120" height="50" rx="8" class="d-box"/><text x="250.0" y="62.0" text-anchor="middle" class="d-t">Chunk</text><text x="250.0" y="79.0" text-anchor="middle" class="d-ts">split into passages</text><line x1="312" y1="65" x2="357" y2="65" class="d-line" marker-end="url(#f72a)"/><rect x="360" y="40" width="120" height="50" rx="8" class="d-box"/><text x="420.0" y="62.0" text-anchor="middle" class="d-t">Embed</text><text x="420.0" y="79.0" text-anchor="middle" class="d-ts">text → vector</text><line x1="482" y1="65" x2="527" y2="65" class="d-line" marker-end="url(#f72a)"/><rect x="530" y="40" width="120" height="50" rx="8" class="d-hi"/><text x="590.0" y="62.0" text-anchor="middle" class="d-t">Vector store</text><text x="590.0" y="79.0" text-anchor="middle" class="d-ts">vectors + text</text><text x="20" y="176" text-anchor="start" class="d-h">Online: every question</text><rect x="20" y="190" width="120" height="50" rx="8" class="d-box"/><text x="80.0" y="212.0" text-anchor="middle" class="d-t">Question</text><text x="80.0" y="229.0" text-anchor="middle" class="d-ts">from user or agent</text><line x1="142" y1="215" x2="177" y2="215" class="d-line" marker-end="url(#f72a)"/><rect x="180" y="190" width="120" height="50" rx="8" class="d-box"/><text x="240.0" y="212.0" text-anchor="middle" class="d-t">Embed</text><text x="240.0" y="229.0" text-anchor="middle" class="d-ts">same model</text><line x1="302" y1="215" x2="337" y2="215" class="d-line" marker-end="url(#f72a)"/><rect x="340" y="190" width="120" height="50" rx="8" class="d-box"/><text x="400.0" y="212.0" text-anchor="middle" class="d-t">Search</text><text x="400.0" y="229.0" text-anchor="middle" class="d-ts">top-k nearest</text><line x1="462" y1="215" x2="497" y2="215" class="d-line" marker-end="url(#f72a)"/><rect x="500" y="190" width="120" height="50" rx="8" class="d-box"/><text x="560.0" y="212.0" text-anchor="middle" class="d-t">Prompt</text><text x="560.0" y="229.0" text-anchor="middle" class="d-ts">question + passages</text><line x1="622" y1="215" x2="657" y2="215" class="d-line" marker-end="url(#f72a)"/><rect x="660" y="190" width="120" height="50" rx="8" class="d-hi"/><text x="720.0" y="212.0" text-anchor="middle" class="d-t">LLM</text><text x="720.0" y="229.0" text-anchor="middle" class="d-ts">answers from them</text><path d="M590 92 V140 H400 V188" class="d-dashl" fill="none" marker-end="url(#f72d)"/><text x="500" y="132" text-anchor="middle" class="d-ts">nearest vectors</text><text x="410" y="284" text-anchor="middle" class="d-ts">The model answers from passages retrieved and placed in its context.</text></svg><div class="figcap">Figure 7.2: Retrieval-augmented generation. Build the index once, then search it for every question.</div></div>

The offline half turns documents into vectors using an embedding model. The idea is the one from §3, applied to whole passages. The online half embeds the question the same way and finds the nearest passages.

**Worked example: scoring by similarity.** "Nearest" usually means **cosine similarity**: the angle between two vectors, from 1 (same direction) to 0 (unrelated). Toy vectors:

| | Vector | Cosine with the query |
|---|---|---|
| Query: "how do I reset my password" | [0.9, 0.1] | |
| A: Password reset steps | [0.8, 0.2] | **0.99** |
| B: Quarterly revenue report | [0.1, 0.9] | 0.22 |
| C: Account security tips | [0.6, 0.5] | 0.83 |

With *k* = 2, passages A and C go into the prompt. B stays out.

RAG has real limits. Chunks cut meaning in the wrong places. The nearest vector is not always the best answer. And a fixed retrieve-once step cannot follow a lead. **Agentic retrieval** lets the model search, read, and search again, which is what a research agent does.

**Managing the context window.** The window is the agent's working memory, and attention's n² cost (§4) makes it expensive. Common techniques:

* **Compaction.** Summarize the history and continue from the summary.
* **Notes.** Write the plan and progress to a file, so a reset loses nothing.
* **Subagents.** Hand a side task to a fresh agent with its own window. It returns only a short summary.
* **Just-in-time retrieval.** Fetch a document when it is needed, not up front.
* **Trimming.** Drop old tool outputs that no longer matter.

### Planning, workflows and multiple agents

The same guide describes five workflow patterns. Each is a fixed shape that you control.

| Pattern | Idea | Use it when |
|---|---|---|
| **Prompt chaining** | A fixed sequence of calls. Each feeds the next | The task splits cleanly into steps |
| **Routing** | Classify the input, then send it down a specialist path | There are distinct categories |
| **Parallelization** | Run independent subtasks or several attempts at once, then combine | Subtasks are independent, or you want a vote |
| **Orchestrator-workers** | A lead model splits the task as it goes and delegates | You cannot predict the subtasks |
| **Evaluator-optimizer** | One call produces, another critiques, repeat | Quality criteria are clear and revision helps |

A true agent goes further: the model itself chooses the next step. Two common behaviors inside the loop:

* **Plan, then execute.** Write a plan first. Revise it when a step fails.
* **Reflect.** Check the last result against the goal before moving on. Retry or change course if it falls short.

**Multiple agents.** An orchestrator can create subagents that work in parallel, each with its own context window. Anthropic reported that this beat a single agent on its internal research evaluation. It also reported the cost: agents used about 4 times the tokens of a chat, and multi-agent systems about 15 times. Its own explanation is that these systems work largely by spending enough tokens on the problem.

That makes them a good fit for broad, parallel tasks such as research. They fit poorly where agents must share one context or depend closely on each other, which includes much coding work.

### How agents fail

Agent runs are long chains of steps, and long chains fail in specific ways.

<div class="fig"><svg viewBox="0 0 830 335" role="img" aria-label="Chance an agent finishes a task correctly versus number of steps, for three per-step reliabilities"><line x1="80" y1="270.0" x2="600" y2="270.0" class="d-axis"/><text x="70" y="274" text-anchor="end" class="d-ts">0%</text><line x1="80" y1="210.0" x2="600" y2="210.0" class="d-axis"/><text x="70" y="214.0" text-anchor="end" class="d-ts">25%</text><line x1="80" y1="150.0" x2="600" y2="150.0" class="d-axis"/><text x="70" y="154.0" text-anchor="end" class="d-ts">50%</text><line x1="80" y1="90.0" x2="600" y2="90.0" class="d-axis"/><text x="70" y="94.0" text-anchor="end" class="d-ts">75%</text><line x1="80" y1="30.0" x2="600" y2="30.0" class="d-axis"/><text x="70" y="34.0" text-anchor="end" class="d-ts">100%</text><text x="80.0" y="290" text-anchor="middle" class="d-ts">1</text><text x="241.3793103448276" y="290" text-anchor="middle" class="d-ts">10</text><text x="420.6896551724138" y="290" text-anchor="middle" class="d-ts">20</text><text x="600.0" y="290" text-anchor="middle" class="d-ts">30</text><text x="340.0" y="312" text-anchor="middle" class="d-t">steps in the task</text><text x="18" y="150.0" text-anchor="middle" class="d-t" transform="rotate(-90 18 150.0)">chance every step is right</text><polyline points="80.0,32.4 97.9,34.8 115.9,37.1 133.8,39.5 151.7,41.8 169.7,44.0 187.6,46.3 205.5,48.5 223.4,50.8 241.4,52.9 259.3,55.1 277.2,57.3 295.2,59.4 313.1,61.5 331.0,63.6 349.0,65.7 366.9,67.7 384.8,69.7 402.8,71.7 420.7,73.7 438.6,75.7 456.6,77.6 474.5,79.5 492.4,81.4 510.3,83.3 528.3,85.2 546.2,87.0 564.1,88.9 582.1,90.7 600.0,92.5" class="d-curve"/><polyline points="80.0,42.0 97.9,53.4 115.9,64.2 133.8,74.5 151.7,84.3 169.7,93.6 187.6,102.4 205.5,110.8 223.4,118.7 241.4,126.3 259.3,133.5 277.2,140.3 295.2,146.8 313.1,153.0 331.0,158.8 349.0,164.4 366.9,169.7 384.8,174.7 402.8,179.4 420.7,184.0 438.6,188.3 456.6,192.4 474.5,196.2 492.4,199.9 510.3,203.4 528.3,206.8 546.2,209.9 564.1,212.9 582.1,215.8 600.0,218.5" class="d-mid"/><polyline points="80.0,54.0 97.9,75.6 115.9,95.0 133.8,112.5 151.7,128.3 169.7,142.5 187.6,155.2 205.5,166.7 223.4,177.0 241.4,186.3 259.3,194.7 277.2,202.2 295.2,209.0 313.1,215.1 331.0,220.6 349.0,225.5 366.9,230.0 384.8,234.0 402.8,237.6 420.7,240.8 438.6,243.7 456.6,246.4 474.5,248.7 492.4,250.9 510.3,252.8 528.3,254.5 546.2,256.0 564.1,257.4 582.1,258.7 600.0,259.8" class="d-warn"/><text x="610" y="96.47191038681274" text-anchor="start" class="d-t">99% per step: 74% at step 30</text><text x="610" y="222.48669665369505" text-anchor="start" class="d-t">95% per step: 21% at step 30</text><text x="610" y="263.8261220139481" text-anchor="start" class="d-t">90% per step: 4% at step 30</text></svg><div class="figcap">Figure 7.3: If each step has a fixed chance of being right, the chance that every step is right falls fast as the task gets longer.</div></div>

If each step succeeds with probability *p*, and a task needs *n* steps that all succeed, the chance of full success is *p* to the power *n*.

| Per-step reliability | 10 steps | 20 steps | 30 steps |
|---|---|---|---|
| 99% | 90% | 82% | 74% |
| 95% | 60% | 36% | 21% |
| 90% | 35% | 12% | 4% |

This is a simplification. It assumes independent steps and no recovery, and a good agent notices and repairs mistakes. But the direction is right: **reliability must be engineered, because it does not come for free.** This is the same repeated-multiplication shape as Figure 2.2.

| Failure | What happens | Defense |
|---|---|---|
| **Invalid tool call** | A tool that does not exist, or bad arguments | Strict schemas, validation before running, clear error messages so the model can retry |
| **Endless loop** | The same action repeats | Step budget, loop detection, timeouts |
| **Compounding errors** | An early mistake poisons later steps | Verification steps, tests, checkpoints, human review at key points |
| **Context clutter** | The window fills, details drop out or distract | Compaction, notes, subagents, trimming |
| **Runaway cost** | Many steps, each re-reading the history | Token and spend budgets, caching, cheaper models for easy steps |
| **Overreach** | Actions nobody asked for | Least-privilege permissions, confirmation before anything irreversible |
| **Prompt injection** | Untrusted text acts as instructions | See the next section |

An agent's failure is not a bad prediction. It is a bad plan, carried out.

### Security: prompt injection

This one deserves its own section because it is structural.

To the model, everything in the context is the same kind of thing: tokens. The attention mechanism (§4) has no built-in notion of "trusted instructions" versus "data". A sentence in a web page, an email or a document can read like an instruction, and the model may follow it. This is **prompt injection**, named after SQL injection because it has the same root cause: mixing trusted and untrusted text in one channel.

Simon Willison's **lethal trifecta** names the three capabilities that make it dangerous when they are combined:

1. Access to **private data**.
2. Exposure to **untrusted content**.
3. The ability to **communicate externally**.

If an agent has all three, an attacker can plant instructions in content the agent will read, and have it send private data out. An email-reading agent is a clean example: anyone can email it.

Defenses, in rough order of strength:

* **Remove a leg.** An agent that cannot send anything out cannot leak what it reads. A related rule of thumb says an agent should have at most two of: processing untrusted input, accessing sensitive systems, and changing state externally.
* **Least privilege.** Give each agent only the tools and data the task needs.
* **Human approval** for irreversible or sensitive actions.
* **Sandboxing.** Run code and browsers in isolated environments.
* **Treat tool output as untrusted.** Filters and classifiers help, but adaptive attacks have repeatedly bypassed them. No complete fix is known, so design assuming some injections will land.

### Evaluating agents

Agents are non-deterministic, so one successful run proves little.

* **Outcome.** Did the task get done? Where possible, check automatically, as coding benchmarks do by running tests.
* **Trajectory.** How many steps, which tools, how many errors, how much cost?
* **Repeat.** Run each task many times. Reliability is a rate, not a yes or no.
* **Regression suite.** Keep a set of tasks and re-run it after every change to the prompt, the tools or the model.

**A build checklist.**

1. Define the task and a way to check success.
2. Try a single call first. Then a workflow. Use an agent only if those fall short.
3. Give it few, clearly described tools. Tool descriptions are prompts too.
4. Decide what lives in memory, and what is retrieved.
5. Set limits: step budget, spend budget, permissions.
6. Log every step and tool call (§8).
7. Evaluate on many runs before trusting it.

### Connecting the dots

| Direction | Section | Link |
|---|---|---|
| ← | §2 RNN and LSTM | The agent loop is recurrence at system level, with readable text as the state. Explicit external memory replaces the unreadable hidden state |
| ← | §3 Tokenization | Tool calls use special tokens and structured output. Everything is metered in tokens |
| ← | §4 Attention | The context window is all attention can see. The n² cost explains why long histories hurt. Attention has no trusted/untrusted split, which is why injection works |
| ← | §5 The Transformer | The decoder-only model and its generation loop are the inner loop. Prefix caching and the KV cache make repeated re-reading affordable |
| ← | §6 Diffusion | A generative model can be a tool the agent calls |
| → | §8 Ops | Traces, evaluation, cost budgets and guardrails are what AgentOps exists to provide |

### Try it, then check yourself

This is a complete agent loop. A scripted stand-in plays the model so it runs offline. Swap the stand-in for a real model call to see the real thing.

```python
import json

def search(query):
    facts = {"eiffel tower completion year": "1889",
             "statue of liberty dedication year": "1886"}
    return facts.get(query.lower(), "no result")

def subtract(a, b):
    return a - b

TOOLS = {"search": search, "subtract": subtract}

def run_agent(llm, goal, max_steps=8):
    messages = [{"role": "user", "content": goal}]
    for _ in range(max_steps):
        reply = llm(messages)            # {"tool", "args"} or {"final"}
        messages.append({"role": "assistant", "content": json.dumps(reply)})
        if "final" in reply:
            return reply["final"], messages
        try:
            result = TOOLS[reply["tool"]](**reply["args"])
        except Exception as e:           # tell the model what went wrong
            result = f"error: {e}"
        messages.append({"role": "tool", "content": str(result)})
    return "stopped: step budget used up", messages

script = iter([
    {"tool": "search", "args": {"query": "Eiffel Tower completion year"}},
    {"tool": "search", "args": {"query": "Statue of Liberty dedication year"}},
    {"tool": "subtract", "args": {"a": 1889, "b": 1886}},
    {"final": "3 years."},
])
goal = ("How many years separate the Statue of Liberty's dedication "
        "from the Eiffel Tower's completion?")
answer, transcript = run_agent(lambda messages: next(script), goal)

print(answer)
for m in transcript:
    print(m["role"], "->", m["content"])
```

Then answer without looking back:

* What is the difference between a workflow and an agent? Name a task where a workflow is the better choice.
* Why does the model never actually run a tool? Who does?
* A run starts with 3,000 tokens and each step adds 1,000. How many tokens are read in total after 6 steps, and what does that show about cost?
* Per-step reliability is 97%. About how likely is a 20-step task to succeed with no recovery?
* Why can an instruction hidden in a web page steer an agent, in terms of how attention treats the context?
* Which leg of the lethal trifecta would you remove from an agent that triages your email, and what does that cost you?
* With 8 agent applications and 30 tools, how many adapters are needed with and without MCP?

### Further reading

* Anthropic, [Building effective agents](https://www.anthropic.com/research/building-effective-agents)
* Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/research/multi-agent-research-system)
* Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629)
* Simon Willison, [The lethal trifecta for AI agents](https://simonwillison.net/2025/jun/16/the-lethal-trifecta/)
* [Model Context Protocol](https://modelcontextprotocol.io), now under the Agentic AI Foundation at the Linux Foundation

---

## 8. The Ops Landscape

### Where this fits

A model on a whiteboard is worth nothing until it runs reliably for real users. **Ops** is the discipline of keeping a system alive after it ships.

The earlier sections each left a bill:

* **§3:** every request is metered in tokens.
* **§4:** a longer context costs more than proportionally.
* **§5:** the weights and the KV cache must fit in memory.
* **§7:** an agent loop can run away, or act when it should not.

This section is where those bills come due.

### The stack: one problem per layer

<div class="fig"><svg viewBox="0 0 830 350" role="img" aria-label="Five Ops layers as a staircase, each adding a new problem to solve"><defs><marker id="f81a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><rect x="10" y="205" width="152" height="95" rx="8" class="d-box"/><text x="86.0" y="229" text-anchor="middle" class="d-h">DevOps</text><text x="86.0" y="247" text-anchor="middle" class="d-ts">focus: code</text><text x="86.0" y="271" text-anchor="middle" class="d-ts">adds: CI/CD, tests,</text><text x="86.0" y="287" text-anchor="middle" class="d-ts">rollback</text><rect x="174" y="163" width="152" height="137" rx="8" class="d-box"/><text x="250.0" y="187" text-anchor="middle" class="d-h">DataOps</text><text x="250.0" y="205" text-anchor="middle" class="d-ts">focus: data</text><text x="250.0" y="229" text-anchor="middle" class="d-ts">adds: quality checks,</text><text x="250.0" y="245" text-anchor="middle" class="d-ts">lineage</text><rect x="338" y="121" width="152" height="179" rx="8" class="d-box"/><text x="414.0" y="145" text-anchor="middle" class="d-h">MLOps</text><text x="414.0" y="163" text-anchor="middle" class="d-ts">focus: models</text><text x="414.0" y="187" text-anchor="middle" class="d-ts">adds: retraining, drift</text><text x="414.0" y="203" text-anchor="middle" class="d-ts">checks, registry</text><rect x="502" y="79" width="152" height="221" rx="8" class="d-box"/><text x="578.0" y="103" text-anchor="middle" class="d-h">LLMOps</text><text x="578.0" y="121" text-anchor="middle" class="d-ts">focus: prompts, scale</text><text x="578.0" y="145" text-anchor="middle" class="d-ts">adds: token budgets,</text><text x="578.0" y="161" text-anchor="middle" class="d-ts">evals, guardrails</text><rect x="666" y="37" width="152" height="263" rx="8" class="d-hi"/><text x="742.0" y="61" text-anchor="middle" class="d-h">AgentOps</text><text x="742.0" y="79" text-anchor="middle" class="d-ts">focus: autonomy</text><text x="742.0" y="103" text-anchor="middle" class="d-ts">adds: traces, budgets,</text><text x="742.0" y="119" text-anchor="middle" class="d-ts">approvals</text><line x1="10" y1="322" x2="816" y2="322" class="d-acc" marker-end="url(#f81a)"/><text x="413" y="342" text-anchor="middle" class="d-ts">each layer keeps the needs of the one before and adds a new kind of uncertainty</text></svg><div class="figcap">Figure 8.1: The Ops layers as a staircase. Each step keeps the needs of the one below and adds a new kind of uncertainty.</div></div>

| Layer | What it manages | The new problem it exists for | What goes wrong without it |
|---|---|---|---|
| **DevOps** | Code | Shipping changes quickly and safely | "Works on my machine". Slow manual releases. No way back |
| **DataOps** | Data pipelines | Bad or late data | An upstream schema change silently corrupts a model |
| **MLOps** | Models | Models decay as the world changes | Accuracy falls for months and nobody notices |
| **LLMOps** | Prompts, fine-tunes, indexes, guardrails | Cost per token, variable output, safety | A prompt tweak doubles the bill or leaks private data |
| **AgentOps** | Whole runs: plans, tool calls, actions | Autonomy. The system picks its own path | An agent loops or acts wrongly while every log line says "200 OK" |

The theme is **increasing uncertainty**. DevOps assumes deterministic code: if the code is correct, the system works. AgentOps assumes a probabilistic system that may take a wrong path. Each layer exists to contain a little more of that uncertainty.

So the question that matters at every layer is the same: *how fast can you detect that something has gone wrong, and correct it?*

**A caution about the labels.** The neat nesting (DevOps inside MLOps inside LLMOps inside AgentOps) is a teaching device. It captures that each layer inherits the previous layer's needs. In practice the terms overlap and vendors use them differently. AgentOps in particular is young: one industry overview describes it as a roughly defined set of emerging practices, and a 2024 research paper frames it as a DevOps paradigm specialized for agents. Use the names as shorthand for the *problems*, not as strict categories.

### DevOps and DataOps: the foundation

**DevOps** treats code as the artifact. Its toolkit:

* **CI/CD:** every change is built, tested and deployed by an automated pipeline.
* **Infrastructure as code:** environments are described in files, so they can be recreated.
* **Observability:** metrics, logs and traces.
* **Rollback:** any release can be undone quickly.

**DataOps** applies the same discipline to data: schema and range checks, freshness alerts, versioned datasets, and **lineage** (knowing where each number came from). In the LLM era, "data" also means the documents behind retrieval (§7). Stale, duplicated or private text in that index is a DataOps failure.

### MLOps: models decay

Why is this not just DevOps? Because the code can stay identical while behavior changes. Models are shaped by data, and the world's data moves.

MLOps adds experiment tracking, a **model registry** (a versioned catalog of trained models), training pipelines, **continuous training**, and monitoring of the model itself. A well-known 2015 paper, *Hidden technical debt in machine learning systems* (Sculley et al.), made the point that the model code is a small part of a real ML system. The surrounding data pipelines and configuration are where the debt piles up.

<div class="fig"><svg viewBox="0 0 830 320" role="img" aria-label="Illustrative live accuracy decaying over weeks and being reset by retraining"><line x1="70" y1="260.0" x2="700" y2="260.0" class="d-axis"/><text x="60" y="264.0" text-anchor="end" class="d-ts">84%</text><line x1="70" y1="216.0" x2="700" y2="216.0" class="d-axis"/><text x="60" y="220.0" text-anchor="end" class="d-ts">86%</text><line x1="70" y1="172.0" x2="700" y2="172.0" class="d-axis"/><text x="60" y="176.0" text-anchor="end" class="d-ts">88%</text><line x1="70" y1="128.0" x2="700" y2="128.0" class="d-axis"/><text x="60" y="132.0" text-anchor="end" class="d-ts">90%</text><line x1="70" y1="84.0" x2="700" y2="84.0" class="d-axis"/><text x="60" y="88.0" text-anchor="end" class="d-ts">92%</text><line x1="70" y1="40.0" x2="700" y2="40.0" class="d-axis"/><text x="60" y="44.0" text-anchor="end" class="d-ts">94%</text><text x="70.0" y="280" text-anchor="middle" class="d-ts">0</text><text x="227.5" y="280" text-anchor="middle" class="d-ts">5</text><text x="385.0" y="280" text-anchor="middle" class="d-ts">10</text><text x="542.5" y="280" text-anchor="middle" class="d-ts">15</text><text x="700.0" y="280" text-anchor="middle" class="d-ts">20</text><text x="385.0" y="302" text-anchor="middle" class="d-t">weeks in production</text><text x="18" y="150.0" text-anchor="middle" class="d-t" transform="rotate(-90 18 150.0)">live accuracy</text><line x1="70" y1="172.0" x2="700" y2="172.0" class="d-mid"/><text x="710" y="176.0" text-anchor="start" class="d-t">alert threshold</text><polyline points="70.0,84.0 101.5,96.1 133.0,108.2 164.5,120.3 196.0,132.4 227.5,144.5 259.0,156.6 290.5,168.7 322.0,180.8 353.5,84.0 385.0,96.1 416.5,108.2 448.0,120.3 479.5,132.4 511.0,144.5 542.5,156.6 574.0,168.7 605.5,180.8 637.0,84.0 668.5,96.1 700.0,108.2" class="d-curve"/><text x="337.75" y="38.0" text-anchor="middle" class="d-ts">alert, retrain, redeploy</text><text x="621.25" y="38.0" text-anchor="middle" class="d-ts">alert, retrain, redeploy</text><text x="70" y="24" text-anchor="start" class="d-h">Illustrative: accuracy erodes as the world changes. Monitoring catches it. Retraining resets it.</text></svg><div class="figcap">Figure 8.2: Drift in one picture. Accuracy erodes, an alert fires, retraining resets it. The numbers are illustrative.</div></div>

**Three kinds of drift:**

| Kind | What changes | Example |
|---|---|---|
| **Data drift** | The distribution of inputs | Customers' average transaction size rises |
| **Concept drift** | The relationship between inputs and the right answer | A new fraud tactic makes a familiar-looking transaction fraudulent |
| **Training-serving skew** | Features are computed differently in training and in production | Training used cleaned text. Production sends raw text |

**Worked example: measuring data drift.** A common measure is the **population stability index (PSI)**. Split a feature into bins. Compare the share of traffic in each bin at training time (*expected*) with today (*actual*). For each bin, add (actual − expected) × ln(actual / expected).

| Bin | Expected | Actual | Contribution |
|---|---|---|---|
| 1 | 10% | 5% | 0.035 |
| 2 | 20% | 15% | 0.014 |
| 3 | 40% | 35% | 0.007 |
| 4 | 20% | 25% | 0.011 |
| 5 | 10% | 20% | 0.069 |
| **PSI** | | | **0.136** |

A common rule of thumb reads below 0.1 as stable, 0.1 to 0.25 as a moderate shift, and above 0.25 as a major shift. So 0.136 says: look into it. Note what it does *not* say. Input drift is an **early warning**, not proof that accuracy fell. Labels often arrive late, so drift on inputs is frequently the only signal you have in time.

### LLMOps: tokens, memory and safety

**What changes.** You usually do not train the model. Your artifacts are a *bundle*: the model version, the prompt, the tool definitions, the retrieval index, the guardrail settings, and the tokenizer (§3). A change to any of them changes behavior, so **version them together**.

Hosted models are updated and retired by their providers. **Pin the exact model version**, and re-run your tests before you move to a new one.

Three concerns dominate.

**1. Cost.** The bill is roughly input tokens × input price + output tokens × output price. Output tokens are typically priced higher. Repeated prefixes can often be cached at a lower price.

**2. Latency and capacity.** Two separate clocks run in every request.

| | What happens | What limits it |
|---|---|---|
| **Time to first token** | The whole prompt is processed in parallel | Compute. Grows with prompt length |
| **Time per output token** | One token at a time (§5's generation loop) | Memory bandwidth |

Why memory bandwidth? Each generated token requires reading every weight once. **Worked example.** A 7-billion-parameter model in fp16 is 14 GB of weights. A GPU with about 2 TB/s of memory bandwidth reads that in 14 / 2,000 = 7 ms. So one request tops out near 140 tokens per second, and a 300-token answer takes about 2.1 seconds after the first token. Serving many requests together shares each weight read across all of them, which is why batching raises throughput.

Capacity is the KV cache from §5. For this model (32 layers, hidden size 4,096), each token needs 2 × 32 × 4,096 × 2 bytes = 524,288 bytes of cache. A 4,096-token request holds about 2.1 GB.

<div class="fig"><svg viewBox="0 0 830 255" role="img" aria-label="GPU memory split between model weights and KV cache for 8, 16 and 30 concurrent requests"><text x="10" y="24" text-anchor="start" class="d-h">One 80 GB GPU serving a 7B model: weights are fixed, the KV cache grows with every request</text><text x="178" y="74" text-anchor="end" class="d-t">8 requests</text><rect x="190" y="52" width="520" height="34" rx="6" class="d-box"/><rect x="190" y="52" width="91.0" height="34" rx="6" class="d-bar"/><rect x="281.0" y="52" width="111.7" height="34" rx="6" class="d-seg2"/><text x="235.5" y="74" text-anchor="middle" class="d-ts">weights 14 GB</text><text x="336.834574848" y="74" text-anchor="middle" class="d-t">KV cache 17 GB</text><text x="720.0" y="74" text-anchor="start" class="d-t">31 GB</text><text x="178" y="126" text-anchor="end" class="d-t">16 requests</text><rect x="190" y="104" width="520" height="34" rx="6" class="d-box"/><rect x="190" y="104" width="91.0" height="34" rx="6" class="d-bar"/><rect x="281.0" y="104" width="223.3" height="34" rx="6" class="d-seg2"/><text x="235.5" y="126" text-anchor="middle" class="d-ts">weights 14 GB</text><text x="392.669149696" y="126" text-anchor="middle" class="d-t">KV cache 34 GB</text><text x="720.0" y="126" text-anchor="start" class="d-t">48 GB</text><text x="178" y="178" text-anchor="end" class="d-t">30 requests</text><rect x="190" y="156" width="520" height="34" rx="6" class="d-box"/><rect x="190" y="156" width="91.0" height="34" rx="6" class="d-bar"/><rect x="281.0" y="156" width="418.8" height="34" rx="6" class="d-seg2"/><text x="235.5" y="178" text-anchor="middle" class="d-ts">weights 14 GB</text><text x="490.37965568000004" y="178" text-anchor="middle" class="d-t">KV cache 64 GB</text><text x="720.0" y="178" text-anchor="start" class="d-t">78 GB</text><text x="10" y="230" text-anchor="start" class="d-ts">Each request holds 4,096 tokens, about 2.1 GB of cache. fp16, 32 layers, hidden size 4,096. Ignores activations and overhead.</text></svg><div class="figcap">Figure 8.3: Capacity planning for one GPU. The weights cost the same however many users there are. The KV cache from §5 does not.</div></div>

On an 80 GB GPU, 14 GB goes to weights. The remaining 66 GB holds about 30 requests of that length. Real systems fit somewhat fewer, because activations and overhead take their share. Techniques that shrink the cache, such as grouped-query attention (sharing keys and values across attention heads) and quantizing the cache, raise the number. Longer contexts lower it. This is §4's cost and §5's memory, turned into a capacity plan.

**3. Quality and safety.** Many LLM outputs have no single correct answer, so evaluation is harder than in classic ML. The toolkit:

* **Golden sets:** fixed inputs with known good outputs or checkable properties.
* **LLM-as-judge:** another model grades the output. It is cheap and scalable, and it has known biases, such as favoring longer answers. Calibrate it against human labels.
* **Human review** of samples.
* **Red-teaming** for jailbreaks and the injection attacks of §7.
* **Guardrails** at runtime: input and output filters, private-data scrubbing, schema checks on structured output.

### AgentOps: observability for runs, not requests

Ordinary monitoring watches requests. Each model call can look perfectly healthy while the *run* goes wrong: a tool returns stale data and the agent carries on, an early mistake poisons later steps, or the same agent takes 8 steps on one input and 60 on another. None of that shows up as an HTTP error.

So AgentOps records the whole run as a **trace**: a tree of timed steps (called *spans*).

<div class="fig"><svg viewBox="0 0 830 345" role="img" aria-label="One agent run drawn as a trace of nested spans over time"><text x="10" y="24" text-anchor="start" class="d-h">One agent run as a trace (timings are illustrative; the tokens match the §7 example)</text><line x1="250" y1="40" x2="250" y2="288" class="d-axis"/><text x="250" y="306" text-anchor="middle" class="d-ts">0 s</text><line x1="314" y1="40" x2="314" y2="288" class="d-axis"/><text x="314" y="306" text-anchor="middle" class="d-ts">1 s</text><line x1="378" y1="40" x2="378" y2="288" class="d-axis"/><text x="378" y="306" text-anchor="middle" class="d-ts">2 s</text><line x1="442" y1="40" x2="442" y2="288" class="d-axis"/><text x="442" y="306" text-anchor="middle" class="d-ts">3 s</text><line x1="506" y1="40" x2="506" y2="288" class="d-axis"/><text x="506" y="306" text-anchor="middle" class="d-ts">4 s</text><line x1="570" y1="40" x2="570" y2="288" class="d-axis"/><text x="570" y="306" text-anchor="middle" class="d-ts">5 s</text><line x1="634" y1="40" x2="634" y2="288" class="d-axis"/><text x="634" y="306" text-anchor="middle" class="d-ts">6 s</text><line x1="698" y1="40" x2="698" y2="288" class="d-axis"/><text x="698" y="306" text-anchor="middle" class="d-ts">7 s</text><text x="10" y="63" text-anchor="start" class="d-t">invoke_agent</text><rect x="250.0" y="48" width="416.0" height="20" rx="4" class="d-box"/><text x="674.0" y="63" text-anchor="start" class="d-ts">6.5 s in total</text><text x="26" y="93" text-anchor="start" class="d-t">chat</text><rect x="250.0" y="78" width="83.2" height="20" rx="4" class="d-bar"/><text x="341.2" y="93" text-anchor="start" class="d-ts">2,000 in · 40 out</text><text x="26" y="123" text-anchor="start" class="d-t">execute_tool: search</text><rect x="333.2" y="108" width="51.2" height="20" rx="4" class="d-seg2"/><text x="26" y="153" text-anchor="start" class="d-t">chat</text><rect x="384.4" y="138" width="70.4" height="20" rx="4" class="d-bar"/><text x="462.8" y="153" text-anchor="start" class="d-ts">2,500 in · 40 out</text><text x="26" y="183" text-anchor="start" class="d-t">execute_tool: search</text><rect x="454.8" y="168" width="44.8" height="20" rx="4" class="d-seg2"/><text x="26" y="213" text-anchor="start" class="d-t">chat</text><rect x="499.6" y="198" width="76.8" height="20" rx="4" class="d-bar"/><text x="584.4" y="213" text-anchor="start" class="d-ts">3,000 in · 30 out</text><text x="26" y="243" text-anchor="start" class="d-t">execute_tool: subtract</text><rect x="576.4" y="228" width="6.4" height="20" rx="4" class="d-seg2"/><text x="26" y="273" text-anchor="start" class="d-t">chat</text><rect x="582.8" y="258" width="83.2" height="20" rx="4" class="d-bar"/><text x="674.0" y="273" text-anchor="start" class="d-ts">3,500 in · 20 out</text><text x="10" y="332" text-anchor="start" class="d-ts">Span names follow OpenTelemetry's GenAI conventions, which are still marked as in development.</text></svg><div class="figcap">Figure 8.4: One agent run as a trace. Model calls and tool calls nest under one parent, so you can see where the time and tokens went.</div></div>

OpenTelemetry, the common tracing standard, has conventions for exactly this. An `invoke_agent` span covers one turn. Model calls appear as `chat` spans, and tool runs as `execute_tool` spans, nested inside. Those conventions are still marked as being in *development*, so pin the version you emit and expect changes.

**What to capture.** Every model call (prompt, output, tokens). Every tool call (arguments, result). The sequence of steps. Time per step. Cost per run. Any subagents spawned.

A warning: a trace contains prompts, user data and tool results. **Treat traces as sensitive data.** Decide what to redact and how long to keep them.

**What to watch:**

| Metric | What it tells you | A sign of trouble |
|---|---|---|
| **Task success rate** | Is the agent doing its job? | Drops below its baseline |
| **Steps per task** (median and 95th percentile) | Confusion and loops | The tail grows |
| **Tool error rate** | Broken tools or bad schemas | A spike after a release |
| **Tokens and cost per run** | The economics | Runs exceeding budget |
| **Latency per step and per run** | User experience | The 95th percentile climbs |
| **Step-budget hits** | Runaway loops | Rising count |
| **Approval requests and denials** | Overreach | Unusual patterns |

**Controls, not just dashboards.** The defenses from §7 live in the harness and run at runtime: a step budget, a spend cap, a tool allowlist, approval gates for risky actions. Observability tells you what happened. Controls limit what *can* happen.

**Worked example: cost per success.** Use the run from §7: 42,500 input tokens and about 2,000 output tokens. With made-up prices of $3 per million input tokens and $15 per million output tokens:

```
42,500 x $3 / 1M  +  2,000 x $15 / 1M  =  $0.1275 + $0.030  =  $0.1575 per run
```

If only 60% of runs succeed, the cost of one *successful* result is $0.1575 / 0.6 = **$0.2625**. Track cost per success, not cost per run. Raising reliability lowers it, just as cutting tokens does.

### Evaluation and release as a pipeline

For an LLM system the **unit of release** is the whole bundle: model, prompt, tools, index and guardrails. Test it, roll it out gradually, and keep a way back.

| Stage | What it does | What it protects against |
|---|---|---|
| **Offline evaluation** | Run a fixed test set before release. Block the release if scores drop | Regressions you can predict |
| **Shadow mode** | The new version sees real traffic, but its outputs are logged, not shown | Surprises from real inputs, with no user impact |
| **Canary** | The new version serves a small slice of users | A large blast radius |
| **A/B test** | Compare two versions on live metrics | Guessing which is better |
| **Rollback** | Revert the entire bundle in one step | A bad release that got through |

Close the loop: **every production failure becomes a test case.** Then the offline suite gets better the longer the system runs.

### Worked example: taking the §7 agent to production

| Layer | What you do |
|---|---|
| **DevOps** | Containerize the harness. Run tool tests in CI. Keep secrets out of prompts. Autoscale. Make rollback one command |
| **DataOps** | Keep the retrieval index fresh, de-duplicated and scrubbed of private data, with lineage back to the source |
| **MLOps** | Pin the model version. Record which version served each run. Re-run the regression suite before any upgrade |
| **LLMOps** | Version prompts. Set token and spend budgets. Cache repeated prefixes. Add guardrails, rate limits and a fallback model |
| **AgentOps** | Trace every run. Set a step budget. Restrict tools to the minimum. Require approval for risky actions. Alert on steps, cost and tool errors |
| **Release** | Offline evaluation, then shadow, then canary, then full. Keep the previous bundle ready to roll back |

An agent's failure is not a bad prediction. It is a bad plan, carried out. This table is how you detect it, bound it and recover from it.

### Connecting the dots

| Direction | Section | Link |
|---|---|---|
| ← | §2 RNN and LSTM | A recurrent model keeps a fixed-size state, so its memory need per request is constant. A Transformer's KV cache grows, which is what Figure 8.3 prices |
| ← | §3 Tokenization | Tokens are the unit of billing. The tokenizer version belongs in the release bundle |
| ← | §4 Attention | Context length drives both prompt-processing time and cache size |
| ← | §5 The Transformer | Weights plus KV cache set capacity. The sequential generation loop sets per-token speed |
| ← | §6 Diffusion | Image generation repeats a network pass for many denoising steps, so its cost scales with the step count in the same way |
| ← | §7 Agents | Step budgets, traces, evaluation and approval gates are the runtime half of the defenses described there |
| → | §9 Self-Check | A way to test yourself on the whole stack |

### Try it, then check yourself

```python
import math, time
from contextlib import contextmanager

# 1. Drift: population stability index
expected = [0.10, 0.20, 0.40, 0.20, 0.10]
actual   = [0.05, 0.15, 0.35, 0.25, 0.20]
psi = sum((a - e) * math.log(a / e) for a, e in zip(actual, expected))
print("PSI", round(psi, 3))

# 2. Serving budget: 7B model, fp16, 32 layers, hidden size 4096
weights_gb = 7e9 * 2 / 1e9
kv_per_token = 2 * 32 * 4096 * 2              # K and V, in bytes
kv_per_request_gb = kv_per_token * 4096 / 1e9
print(weights_gb, round(kv_per_request_gb, 2),
      int((80 - weights_gb) // kv_per_request_gb))

# 3. Cost per success, with made-up prices ($3 and $15 per million tokens)
cost = 42_500 * 3e-6 + 2_000 * 15e-6
print(round(cost, 4), round(cost / 0.6, 4))

# 4. A tiny tracer
spans = []

@contextmanager
def span(name, **attrs):
    start = time.perf_counter()
    try:
        yield
    finally:
        ms = round((time.perf_counter() - start) * 1000, 1)
        spans.append({"name": name, "ms": ms, **attrs})

with span("invoke_agent"):
    with span("chat", tokens_in=2000):
        time.sleep(0.01)
    with span("execute_tool", tool="search"):
        time.sleep(0.005)

for s in spans:
    print(s)        # children finish first; times vary
```

Then answer without looking back:

* Why do request-level logs miss most agent failures? What does a trace add?
* PSI is 0.14. What does that tell you, and what does it not tell you? What would you check first?
* Work out the KV cache per token for a model with 24 layers, hidden size 2,048, in fp16.
* Decoding is limited by memory bandwidth, yet batching raises throughput. Why?
* A run costs $0.16 and succeeds 60% of the time. What does one success cost, and what are two ways to lower it?
* Why must the model, prompt, tools and index be versioned and released together?
* Which release stage shows you real-world behavior without exposing any user to it?

### Further reading

* OpenTelemetry, [Semantic conventions for generative AI agent spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-agent-spans/)
* Dong, Lu and Zhu, [AgentOps: Enabling Observability of LLM Agents](https://arxiv.org/abs/2411.05285) (2024)
* Sculley et al., *Hidden technical debt in machine learning systems* (NeurIPS 2015)

---

## 9. Self-Check Exercises

* Draw the Transformer block from memory
* Explain self-attention in two minutes without jargon
* Explain why an agent needs memory
* Walk through BPE on a small word list
* Contrast autoregressive generation with diffusion
* Describe how you would detect drift, a hallucination, or a bad tool call

When explaining attention, draw the matrices. It shows the mechanics, not just the vocabulary.

---

## Enrichment log

Sections get deepened one at a time. Add dated notes here.

* 2026-12-14: **§4 Attention** expanded: bridge from §2 and §3, step-by-step mechanism, worked numeric example, self/cross/causal variants, limits, links to later sections, runnable code.
* 2026-12-14: **§5 The Transformer** expanded: limits of bare attention, block and full-model diagram, positional encoding with worked table, multi-head, FFN/residual/layer-norm, encoder/decoder families, training vs generation with KV cache, parameter-count check against GPT-2 small, runnable code.
* 2026-12-14: **§3 Tokenization** expanded: pipeline, choice of unit, how tokenizers are trained (decisions, BPE algorithm with worked example, WordPiece and Unigram), vocabulary-size trade-off, embedding lookup, special tokens, quirks, runnable BPE trainer.
* 2026-12-14: **§2 RNN and LSTM** expanded: recurrence and BPTT, worked forgetting example, vanishing/exploding gradients with chart, sequential and bottleneck limits, LSTM gates with a numeric step, GRU and variants, side-by-side comparison with Transformers, runnable code.
* 2026-12-14: **§7 Agents** expanded: workflow-vs-agent spectrum, the agent loop, tool calling and MCP, cost of the loop, memory and RAG, workflow patterns and multi-agent, compounding failures, prompt injection and the lethal trifecta, evaluation, runnable agent loop.
* 2026-12-14: **§8 The Ops Landscape** expanded: one-problem-per-layer stack with a terminology caution, drift with a worked PSI, serving budget (weights, KV cache, decode speed), agent traces and metrics, cost per success, evaluation and release pipeline, production worked example, runnable code.
