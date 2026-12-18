---
layout: chapter
title: "The Transformer"
chapter: 6
permalink: /transformer/
description: >
  Communicate, then compute: positional encoding, multi-head attention, residuals, layer norm and the block you can stack.
---


### One layer is not enough

[Attention]({{ '/attention/' | relative_url }}) gave us one attention layer. It is powerful, and it is incomplete:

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

Stack the block *N* times. [Embeddings]({{ '/word2vec/' | relative_url }}) go in at the bottom. A probability for every vocabulary token comes out at the top.

<div class="fig"><svg viewBox="0 0 760 450" role="img" aria-label="The whole Transformer on the left, one block expanded on the right"><defs><marker id="f51a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f51r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><rect x="25" y="395" width="170" height="34" rx="8" class="d-box"/><text x="110.0" y="417.0" text-anchor="middle" class="d-t">Token IDs</text><rect x="25" y="325" width="170" height="46" rx="8" class="d-box"/><text x="110.0" y="345.0" text-anchor="middle" class="d-t">Embedding</text><text x="110.0" y="362.0" text-anchor="middle" class="d-ts">+ position</text><rect x="25" y="185" width="170" height="110" rx="8" class="d-hi"/><text x="110.0" y="237.0" text-anchor="middle" class="d-t">Transformer block</text><text x="110.0" y="254.0" text-anchor="middle" class="d-ts">repeated × N</text><rect x="25" y="125" width="170" height="34" rx="8" class="d-box"/><text x="110.0" y="147.0" text-anchor="middle" class="d-t">Linear → vocabulary</text><rect x="25" y="70" width="170" height="34" rx="8" class="d-box"/><text x="110.0" y="92.0" text-anchor="middle" class="d-t">Softmax</text><text x="110" y="48" text-anchor="middle" class="d-ts">next-token probabilities</text><line x1="110" y1="393" x2="110" y2="373" class="d-line" marker-end="url(#f51a)"/><line x1="110" y1="323" x2="110" y2="297" class="d-line" marker-end="url(#f51a)"/><line x1="110" y1="183" x2="110" y2="161" class="d-line" marker-end="url(#f51a)"/><line x1="110" y1="123" x2="110" y2="106" class="d-line" marker-end="url(#f51a)"/><line x1="110" y1="68" x2="110" y2="56" class="d-line" marker-end="url(#f51a)"/><line x1="195" y1="185" x2="395" y2="55" class="d-dashl"/><line x1="195" y1="295" x2="395" y2="430" class="d-dashl"/><rect x="395" y="55" width="350" height="375" rx="10" class="d-dash"/><text x="570" y="76" text-anchor="middle" class="d-h">One block, zoomed in</text><text x="520" y="420" text-anchor="middle" class="d-ts">input (n×d)</text><rect x="420" y="335" width="200" height="40" rx="8" class="d-box"/><text x="520.0" y="360.0" text-anchor="middle" class="d-t">Multi-head attention</text><rect x="420" y="265" width="200" height="34" rx="8" class="d-box"/><text x="520.0" y="287.0" text-anchor="middle" class="d-t">Add &amp; Norm</text><rect x="420" y="195" width="200" height="40" rx="8" class="d-box"/><text x="520.0" y="220.0" text-anchor="middle" class="d-t">Feed-forward</text><rect x="420" y="125" width="200" height="34" rx="8" class="d-box"/><text x="520.0" y="147.0" text-anchor="middle" class="d-t">Add &amp; Norm</text><text x="520" y="108" text-anchor="middle" class="d-ts">output (n×d)</text><line x1="520" y1="406" x2="520" y2="377" class="d-line" marker-end="url(#f51a)"/><line x1="520" y1="335" x2="520" y2="301" class="d-line" marker-end="url(#f51a)"/><line x1="520" y1="265" x2="520" y2="237" class="d-line" marker-end="url(#f51a)"/><line x1="520" y1="195" x2="520" y2="161" class="d-line" marker-end="url(#f51a)"/><line x1="520" y1="125" x2="520" y2="114" class="d-line" marker-end="url(#f51a)"/><path d="M520 392 H665 V282 H622" class="d-acc" marker-end="url(#f51r)"/><path d="M520 250 H665 V142 H622" class="d-acc" marker-end="url(#f51r)"/><circle cx="520" cy="392" r="3.5" class="d-dot"/><circle cx="520" cy="250" r="3.5" class="d-dot"/><text x="673" y="340" text-anchor="start" class="d-ts">residual</text><text x="673" y="200" text-anchor="start" class="d-ts">residual</text></svg><div class="figcap">The whole model on the left, one block on the right. The accent paths are residual connections.</div></div>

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

<div class="fig"><svg viewBox="0 0 760 310" role="img" aria-label="Sinusoidal position codes: fast to slow waves"><text x="20" y="22" text-anchor="start" class="d-h">Four slices of the position code (d = 16): fast waves to slow waves</text><line x1="150" y1="70" x2="730" y2="70" class="d-axis"/><polyline points="150.0,70.0 152.9,59.5 155.8,51.5 158.7,48.1 161.6,50.0 164.5,56.8 167.4,66.9 170.3,77.7 173.2,86.6 176.1,91.5 179.0,91.1 181.9,85.5 184.8,76.1 187.7,65.3 190.6,55.5 193.5,49.4 196.4,48.2 199.3,52.4 202.2,60.9 205.1,71.7 208.0,82.0 210.9,89.4 213.8,92.0 216.7,89.3 219.6,81.8 222.5,71.5 225.4,60.8 228.3,52.3 231.2,48.2 234.1,49.4 237.0,55.7 239.9,65.5 242.8,76.3 245.7,85.7 248.6,91.2 251.5,91.5 254.4,86.5 257.3,77.5 260.2,66.7 263.1,56.7 266.0,49.9 268.9,48.1 271.8,51.6 274.7,59.6 277.6,70.2 280.5,80.7 283.4,88.6 286.3,92.0 289.2,89.9 292.1,83.0 295.0,72.9 297.9,62.1 300.8,53.2 303.7,48.5 306.6,49.0 309.5,54.6 312.4,64.0 315.3,74.9 318.2,84.6 321.1,90.7 324.0,91.7 326.9,87.4 329.8,78.9 332.7,68.2 335.6,57.9 338.5,50.6 341.4,48.0 344.3,50.8 347.2,58.4 350.1,68.7 353.0,79.4 355.9,87.8 358.8,91.8 361.7,90.5 364.6,84.2 367.5,74.4 370.4,63.5 373.3,54.2 376.2,48.8 379.1,48.6 382.0,53.6 384.9,62.6 387.8,73.5 390.7,83.5 393.6,90.2 396.5,91.9 399.4,88.3 402.3,80.2 405.2,69.6 408.1,59.1 411.0,51.3 413.9,48.0 416.8,50.2 419.7,57.1 422.6,67.3 425.5,78.1 428.4,86.9 431.3,91.6 434.2,91.0 437.1,85.2 440.0,75.8 442.9,64.9 445.8,55.3 448.7,49.2 451.6,48.3 454.5,52.7 457.4,61.3 460.3,72.0 463.2,82.3 466.1,89.5 469.0,92.0 471.9,89.1 474.8,81.5 477.7,71.1 480.6,60.4 483.5,52.1 486.4,48.2 489.3,49.6 492.2,56.0 495.1,65.8 498.0,76.7 500.9,85.9 503.8,91.3 506.7,91.4 509.6,86.3 512.5,77.2 515.4,66.3 518.3,56.4 521.2,49.8 524.1,48.1 527.0,51.8 529.9,60.0 532.8,70.6 535.7,81.1 538.6,88.8 541.5,92.0 544.4,89.8 547.3,82.7 550.2,72.5 553.1,61.7 556.0,53.0 558.9,48.4 561.8,49.1 564.7,54.9 567.6,64.4 570.5,75.3 573.4,84.9 576.3,90.8 579.2,91.7 582.1,87.2 585.0,78.5 587.9,67.8 590.8,57.5 593.7,50.4 596.6,48.0 599.5,51.0 602.4,58.7 605.3,69.1 608.2,79.8 611.1,88.0 614.0,91.9 616.9,90.4 619.8,83.9 622.7,74.0 625.6,63.1 628.5,53.9 631.4,48.7 634.3,48.7 637.2,53.9 640.1,63.0 643.0,73.9 645.9,83.8 648.8,90.3 651.7,91.9 654.6,88.1 657.5,79.9 660.4,69.2 663.3,58.8 666.2,51.1 669.1,48.0 672.0,50.3 674.9,57.5 677.8,67.7 680.7,78.4 683.6,87.1 686.5,91.7 689.4,90.9 692.3,85.0 695.2,75.4 698.1,64.5 701.0,55.0 703.9,49.1 706.8,48.4 709.7,52.9 712.6,61.6 715.5,72.4 718.4,82.6 721.3,89.7 724.2,92.0 727.1,88.9 730.0,81.1" class="d-curve"/><text x="20" y="68" text-anchor="start" class="d-t">dim 0</text><text x="20" y="84" text-anchor="start" class="d-ts">period ≈ 6 tokens</text><line x1="150" y1="130" x2="730" y2="130" class="d-axis"/><polyline points="150.0,130.0 152.9,126.5 155.8,123.2 158.7,120.0 161.6,117.0 164.5,114.4 167.4,112.1 170.3,110.3 173.2,109.0 176.1,108.2 179.0,108.0 181.9,108.3 184.8,109.2 187.7,110.5 190.6,112.4 193.5,114.7 196.4,117.4 199.3,120.4 202.2,123.6 205.1,127.0 208.0,130.5 210.9,133.9 213.8,137.3 216.7,140.5 219.6,143.4 222.5,146.0 225.4,148.1 228.3,149.9 231.2,151.1 234.1,151.8 237.0,152.0 239.9,151.6 242.8,150.7 245.7,149.2 248.6,147.3 251.5,145.0 254.4,142.3 257.3,139.2 260.2,136.0 263.1,132.6 266.0,129.1 268.9,125.6 271.8,122.3 274.7,119.2 277.6,116.3 280.5,113.7 283.4,111.6 286.3,109.9 289.2,108.8 292.1,108.1 295.0,108.0 297.9,108.5 300.8,109.5 303.7,111.0 306.6,113.0 309.5,115.4 312.4,118.1 315.3,121.2 318.2,124.5 321.1,127.9 324.0,131.4 326.9,134.8 329.8,138.1 332.7,141.2 335.6,144.1 338.5,146.6 341.4,148.6 344.3,150.2 347.2,151.3 350.1,151.9 353.0,151.9 355.9,151.4 358.8,150.4 361.7,148.8 364.6,146.8 367.5,144.3 370.4,141.5 373.3,138.4 376.2,135.1 379.1,131.7 382.0,128.2 384.9,124.8 387.8,121.5 390.7,118.4 393.6,115.6 396.5,113.1 399.4,111.1 402.3,109.6 405.2,108.5 408.1,108.0 411.0,108.1 413.9,108.7 416.8,109.8 419.7,111.4 422.6,113.5 425.5,116.0 428.4,118.9 431.3,122.0 434.2,125.4 437.1,128.8 440.0,132.3 442.9,135.7 445.8,139.0 448.7,142.0 451.6,144.8 454.5,147.2 457.4,149.1 460.3,150.6 463.2,151.6 466.1,152.0 469.0,151.9 471.9,151.2 474.8,150.0 477.7,148.3 480.6,146.2 483.5,143.6 486.4,140.7 489.3,137.5 492.2,134.2 495.1,130.7 498.0,127.3 500.9,123.9 503.8,120.6 506.7,117.6 509.6,114.9 512.5,112.6 515.4,110.7 518.3,109.3 521.2,108.4 524.1,108.0 527.0,108.2 529.9,108.9 532.8,110.2 535.7,112.0 538.6,114.2 541.5,116.8 544.4,119.7 547.3,122.9 550.2,126.2 553.1,129.7 556.0,133.2 558.9,136.6 561.8,139.8 564.7,142.8 567.6,145.4 570.5,147.7 573.4,149.5 576.3,150.9 579.2,151.7 582.1,152.0 585.0,151.7 587.9,150.9 590.8,149.6 593.7,147.8 596.6,145.5 599.5,142.9 602.4,139.9 605.3,136.7 608.2,133.3 611.1,129.8 614.0,126.4 616.9,123.0 619.8,119.8 622.7,116.9 625.6,114.2 628.5,112.0 631.4,110.3 634.3,109.0 637.2,108.2 640.1,108.0 643.0,108.3 645.9,109.2 648.8,110.6 651.7,112.5 654.6,114.8 657.5,117.5 660.4,120.5 663.3,123.7 666.2,127.1 669.1,130.6 672.0,134.1 674.9,137.4 677.8,140.6 680.7,143.5 683.6,146.1 686.5,148.2 689.4,149.9 692.3,151.2 695.2,151.8 698.1,152.0 701.0,151.6 703.9,150.6 706.8,149.2 709.7,147.2 712.6,144.9 715.5,142.1 718.4,139.1 721.3,135.8 724.2,132.4 727.1,128.9 730.0,125.5" class="d-curve"/><text x="20" y="128" text-anchor="start" class="d-t">dim 2</text><text x="20" y="144" text-anchor="start" class="d-ts">period ≈ 20 tokens</text><line x1="150" y1="190" x2="730" y2="190" class="d-axis"/><polyline points="150.0,190.0 152.9,188.9 155.8,187.8 158.7,186.7 161.6,185.6 164.5,184.6 167.4,183.5 170.3,182.5 173.2,181.4 176.1,180.4 179.0,179.5 181.9,178.5 184.8,177.6 187.7,176.7 190.6,175.8 193.5,175.0 196.4,174.2 199.3,173.5 202.2,172.8 205.1,172.1 208.0,171.5 210.9,170.9 213.8,170.4 216.7,169.9 219.6,169.5 222.5,169.1 225.4,168.8 228.3,168.5 231.2,168.3 234.1,168.2 237.0,168.1 239.9,168.0 242.8,168.0 245.7,168.1 248.6,168.2 251.5,168.4 254.4,168.6 257.3,168.9 260.2,169.2 263.1,169.6 266.0,170.0 268.9,170.5 271.8,171.0 274.7,171.6 277.6,172.2 280.5,172.9 283.4,173.6 286.3,174.3 289.2,175.1 292.1,176.0 295.0,176.8 297.9,177.7 300.8,178.7 303.7,179.6 306.6,180.6 309.5,181.6 312.4,182.6 315.3,183.7 318.2,184.7 321.1,185.8 324.0,186.9 326.9,188.0 329.8,189.1 332.7,190.2 335.6,191.3 338.5,192.4 341.4,193.5 344.3,194.6 347.2,195.6 350.1,196.7 353.0,197.7 355.9,198.7 358.8,199.7 361.7,200.7 364.6,201.7 367.5,202.6 370.4,203.5 373.3,204.3 376.2,205.1 379.1,205.9 382.0,206.6 384.9,207.3 387.8,208.0 390.7,208.6 393.6,209.2 396.5,209.7 399.4,210.2 402.3,210.6 405.2,210.9 408.1,211.2 411.0,211.5 413.9,211.7 416.8,211.9 419.7,212.0 422.6,212.0 425.5,212.0 428.4,211.9 431.3,211.8 434.2,211.6 437.1,211.4 440.0,211.1 442.9,210.8 445.8,210.4 448.7,209.9 451.6,209.4 454.5,208.9 457.4,208.3 460.3,207.7 463.2,207.0 466.1,206.3 469.0,205.5 471.9,204.7 474.8,203.9 477.7,203.0 480.6,202.1 483.5,201.2 486.4,200.2 489.3,199.2 492.2,198.2 495.1,197.2 498.0,196.1 500.9,195.1 503.8,194.0 506.7,192.9 509.6,191.8 512.5,190.7 515.4,189.6 518.3,188.5 521.2,187.4 524.1,186.3 527.0,185.3 529.9,184.2 532.8,183.1 535.7,182.1 538.6,181.1 541.5,180.1 544.4,179.1 547.3,178.2 550.2,177.3 553.1,176.4 556.0,175.5 558.9,174.7 561.8,174.0 564.7,173.2 567.6,172.5 570.5,171.9 573.4,171.3 576.3,170.7 579.2,170.2 582.1,169.8 585.0,169.4 587.9,169.0 590.8,168.7 593.7,168.5 596.6,168.3 599.5,168.1 602.4,168.0 605.3,168.0 608.2,168.0 611.1,168.1 614.0,168.2 616.9,168.4 619.8,168.7 622.7,169.0 625.6,169.3 628.5,169.7 631.4,170.2 634.3,170.7 637.2,171.2 640.1,171.8 643.0,172.4 645.9,173.1 648.8,173.8 651.7,174.6 654.6,175.4 657.5,176.3 660.4,177.1 663.3,178.0 666.2,179.0 669.1,179.9 672.0,180.9 674.9,181.9 677.8,183.0 680.7,184.0 683.6,185.1 686.5,186.2 689.4,187.3 692.3,188.4 695.2,189.5 698.1,190.6 701.0,191.7 703.9,192.7 706.8,193.8 709.7,194.9 712.6,196.0 715.5,197.0 718.4,198.1 721.3,199.1 724.2,200.1 727.1,201.0 730.0,202.0" class="d-curve"/><text x="20" y="188" text-anchor="start" class="d-t">dim 4</text><text x="20" y="204" text-anchor="start" class="d-ts">period ≈ 63 tokens</text><line x1="150" y1="250" x2="730" y2="250" class="d-axis"/><polyline points="150.0,250.0 152.9,249.7 155.8,249.3 158.7,249.0 161.6,248.6 164.5,248.3 167.4,247.9 170.3,247.6 173.2,247.2 176.1,246.9 179.0,246.5 181.9,246.2 184.8,245.9 187.7,245.5 190.6,245.2 193.5,244.8 196.4,244.5 199.3,244.2 202.2,243.8 205.1,243.5 208.0,243.2 210.9,242.8 213.8,242.5 216.7,242.2 219.6,241.9 222.5,241.5 225.4,241.2 228.3,240.9 231.2,240.6 234.1,240.3 237.0,240.0 239.9,239.6 242.8,239.3 245.7,239.0 248.6,238.7 251.5,238.4 254.4,238.1 257.3,237.9 260.2,237.6 263.1,237.3 266.0,237.0 268.9,236.7 271.8,236.4 274.7,236.2 277.6,235.9 280.5,235.6 283.4,235.4 286.3,235.1 289.2,234.9 292.1,234.6 295.0,234.4 297.9,234.1 300.8,233.9 303.7,233.6 306.6,233.4 309.5,233.2 312.4,233.0 315.3,232.7 318.2,232.5 321.1,232.3 324.0,232.1 326.9,231.9 329.8,231.7 332.7,231.5 335.6,231.3 338.5,231.2 341.4,231.0 344.3,230.8 347.2,230.6 350.1,230.5 353.0,230.3 355.9,230.2 358.8,230.0 361.7,229.9 364.6,229.7 367.5,229.6 370.4,229.5 373.3,229.4 376.2,229.2 379.1,229.1 382.0,229.0 384.9,228.9 387.8,228.8 390.7,228.7 393.6,228.6 396.5,228.6 399.4,228.5 402.3,228.4 405.2,228.4 408.1,228.3 411.0,228.2 413.9,228.2 416.8,228.1 419.7,228.1 422.6,228.1 425.5,228.1 428.4,228.0 431.3,228.0 434.2,228.0 437.1,228.0 440.0,228.0 442.9,228.0 445.8,228.0 448.7,228.0 451.6,228.1 454.5,228.1 457.4,228.1 460.3,228.2 463.2,228.2 466.1,228.3 469.0,228.3 471.9,228.4 474.8,228.4 477.7,228.5 480.6,228.6 483.5,228.7 486.4,228.8 489.3,228.9 492.2,229.0 495.1,229.1 498.0,229.2 500.9,229.3 503.8,229.4 506.7,229.5 509.6,229.7 512.5,229.8 515.4,229.9 518.3,230.1 521.2,230.2 524.1,230.4 527.0,230.5 529.9,230.7 532.8,230.9 535.7,231.0 538.6,231.2 541.5,231.4 544.4,231.6 547.3,231.8 550.2,232.0 553.1,232.2 556.0,232.4 558.9,232.6 561.8,232.8 564.7,233.0 567.6,233.3 570.5,233.5 573.4,233.7 576.3,234.0 579.2,234.2 582.1,234.4 585.0,234.7 587.9,234.9 590.8,235.2 593.7,235.5 596.6,235.7 599.5,236.0 602.4,236.3 605.3,236.5 608.2,236.8 611.1,237.1 614.0,237.4 616.9,237.7 619.8,237.9 622.7,238.2 625.6,238.5 628.5,238.8 631.4,239.1 634.3,239.4 637.2,239.7 640.1,240.0 643.0,240.4 645.9,240.7 648.8,241.0 651.7,241.3 654.6,241.6 657.5,242.0 660.4,242.3 663.3,242.6 666.2,242.9 669.1,243.3 672.0,243.6 674.9,243.9 677.8,244.3 680.7,244.6 683.6,244.9 686.5,245.3 689.4,245.6 692.3,246.0 695.2,246.3 698.1,246.6 701.0,247.0 703.9,247.3 706.8,247.7 709.7,248.0 712.6,248.4 715.5,248.7 718.4,249.1 721.3,249.4 724.2,249.8 727.1,250.1 730.0,250.5" class="d-curve"/><text x="20" y="248" text-anchor="start" class="d-t">dim 6</text><text x="20" y="264" text-anchor="start" class="d-ts">period ≈ 199 tokens</text><text x="150.0" y="296" text-anchor="middle" class="d-ts">0</text><text x="295.0" y="296" text-anchor="middle" class="d-ts">25</text><text x="440.0" y="296" text-anchor="middle" class="d-ts">50</text><text x="585.0" y="296" text-anchor="middle" class="d-ts">75</text><text x="730.0" y="296" text-anchor="middle" class="d-ts">100</text><text x="130" y="296" text-anchor="end" class="d-ts">position</text></svg><div class="figcap">Position codes are waves of different speeds. Each position gets a distinct combination.</div></div>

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

<div class="fig"><svg viewBox="0 0 780 345" role="img" aria-label="Multi-head attention: several heads in parallel, concatenated and mixed"><defs><marker id="f52a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker></defs><rect x="10" y="127" width="90" height="60" rx="8" class="d-box"/><text x="55.0" y="154.0" text-anchor="middle" class="d-t">X</text><text x="55.0" y="171.0" text-anchor="middle" class="d-ts">n×d</text><rect x="170" y="20" width="220" height="54" rx="8" class="d-box"/><text x="280.0" y="44.0" text-anchor="middle" class="d-t">Head 1</text><text x="280.0" y="61.0" text-anchor="middle" class="d-ts">own W_Q, W_K, W_V → n×d_k</text><rect x="170" y="100" width="220" height="54" rx="8" class="d-box"/><text x="280.0" y="124.0" text-anchor="middle" class="d-t">Head 2</text><text x="280.0" y="141.0" text-anchor="middle" class="d-ts">own W_Q, W_K, W_V → n×d_k</text><rect x="170" y="240" width="220" height="54" rx="8" class="d-box"/><text x="280.0" y="264.0" text-anchor="middle" class="d-t">Head h</text><text x="280.0" y="281.0" text-anchor="middle" class="d-ts">own W_Q, W_K, W_V → n×d_k</text><circle cx="280" cy="188" r="2.6" class="d-head"/><circle cx="280" cy="199" r="2.6" class="d-head"/><circle cx="280" cy="210" r="2.6" class="d-head"/><rect x="450" y="117" width="100" height="80" rx="8" class="d-box"/><text x="500.0" y="154.0" text-anchor="middle" class="d-t">Concat</text><text x="500.0" y="171.0" text-anchor="middle" class="d-ts">n×(h·d_k) = n×d</text><rect x="590" y="137" width="80" height="40" rx="8" class="d-box"/><text x="630.0" y="162.0" text-anchor="middle" class="d-t">×W_O</text><rect x="700" y="127" width="70" height="60" rx="8" class="d-hi"/><text x="735.0" y="154.0" text-anchor="middle" class="d-t">Output</text><text x="735.0" y="171.0" text-anchor="middle" class="d-ts">n×d</text><line x1="100" y1="157" x2="170" y2="47" class="d-line" marker-end="url(#f52a)"/><line x1="390" y1="47" x2="450" y2="135" class="d-line" marker-end="url(#f52a)"/><line x1="100" y1="157" x2="170" y2="127" class="d-line" marker-end="url(#f52a)"/><line x1="390" y1="127" x2="450" y2="157" class="d-line" marker-end="url(#f52a)"/><line x1="100" y1="157" x2="170" y2="267" class="d-line" marker-end="url(#f52a)"/><line x1="390" y1="267" x2="450" y2="180" class="d-line" marker-end="url(#f52a)"/><line x1="550" y1="157" x2="590" y2="157" class="d-line" marker-end="url(#f52a)"/><line x1="670" y1="157" x2="700" y2="157" class="d-line" marker-end="url(#f52a)"/><text x="390" y="320" text-anchor="middle" class="d-ts">Each head attends in its own smaller subspace (d_k = d / h). Concatenate, then W_O mixes the heads back to d.</text></svg><div class="figcap">Multi-head attention. The same mechanism as Attention, run h times in parallel on smaller slices.</div></div>

**Numbers.** In the original base model, *d* = 512 and *h* = 8, so each head has `d_k` = 64. Eight heads of width 64 cost about the same as one head of width 512. You get several views for roughly the price of one.

**A caution.** Some heads learn recognizable jobs, such as attending to the previous token. Many are hard to interpret, and some are redundant. Do not expect a clean "this head does grammar" story.

**In code.** [`MultiHeadAttention`](https://github.com/ratulb/chargpt/blob/749c6af5128f75e74367c30d8bde2af187c46438/chargpt.mojo#L175-L267) - fused QKV in one matmul, the causal `tril` mask, and `inv_scale = 1/√head_dim`.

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

**Example.** Take the vector [1, 2, 3, 4]. Its mean is 2.5 and its standard deviation is 1.118.

```
([1, 2, 3, 4] - 2.5) / 1.118  =  [-1.342, -0.447, 0.447, 1.342]
```

**Order of the parts.** The original paper normalizes *after* each sublayer (post-norm, as drawn above). Most modern LLMs normalize *before* it (pre-norm). Same parts, different order, and it trains more stably when deep.

### Three families: encoder, decoder, or both

The block is the same. What differs is the attention and the wiring.

| Family | Attention | Examples | Good at |
|---|---|---|---|
| **Encoder-only** | Bidirectional self-attention. Every token sees all others | [BERT]({{ '/extras/bert/' | relative_url }}) | Understanding: classification, search, embeddings |
| **Decoder-only** | Causal self-attention. Tokens see only the past | GPT family, Llama | Generation: chat, code, agents |
| **Encoder-decoder** | Encoder bidirectional. Decoder causal, plus cross-attention to the encoder | Original Transformer, T5 | Translation, summarization |

A decoder block has three sublayers: masked self-attention, then cross-attention (only in encoder-decoder models), then the feed-forward network. Each is wrapped in a residual connection and a norm.

Most current LLMs are **decoder-only**. When later topics say "the LLM", this is what they mean.

### Training versus generation

**Training** is parallel. Feed in a whole sequence. The causal mask stops each position from seeing the future. Every position predicts the token that follows it, so one pass yields *n* lessons.

The loss is cross-entropy. If the model gave the correct next token probability 0.25, the loss for that position is -ln(0.25) ≈ 1.39. A confident correct answer costs close to 0.

**Generation** is sequential. The model cannot write token 5 before token 4 exists.

<div class="fig"><svg viewBox="0 0 800 215" role="img" aria-label="Autoregressive generation loop: model, probabilities, choose a token, append, repeat"><defs><marker id="f54a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head"/></marker><marker id="f54r" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" class="d-head-acc"/></marker></defs><rect x="10" y="40" width="125" height="56" rx="8" class="d-box"/><text x="72.5" y="65.0" text-anchor="middle" class="d-t">Prompt</text><text x="72.5" y="82.0" text-anchor="middle" class="d-ts">token IDs</text><line x1="137" y1="68" x2="162" y2="68" class="d-line" marker-end="url(#f54a)"/><rect x="165" y="40" width="125" height="56" rx="8" class="d-hi"/><text x="227.5" y="65.0" text-anchor="middle" class="d-t">Transformer</text><text x="227.5" y="82.0" text-anchor="middle" class="d-ts">one forward pass</text><line x1="292" y1="68" x2="317" y2="68" class="d-line" marker-end="url(#f54a)"/><rect x="320" y="40" width="125" height="56" rx="8" class="d-box"/><text x="382.5" y="65.0" text-anchor="middle" class="d-t">Probabilities</text><text x="382.5" y="82.0" text-anchor="middle" class="d-ts">over the vocabulary</text><line x1="447" y1="68" x2="472" y2="68" class="d-line" marker-end="url(#f54a)"/><rect x="475" y="40" width="125" height="56" rx="8" class="d-box"/><text x="537.5" y="65.0" text-anchor="middle" class="d-t">Choose a token</text><text x="537.5" y="82.0" text-anchor="middle" class="d-ts">argmax or sample</text><line x1="602" y1="68" x2="627" y2="68" class="d-line" marker-end="url(#f54a)"/><rect x="630" y="40" width="125" height="56" rx="8" class="d-box"/><text x="692.5" y="65.0" text-anchor="middle" class="d-t">Append</text><text x="692.5" y="82.0" text-anchor="middle" class="d-ts">to the input</text><path d="M692 98 V165 H227 V100" class="d-acc" marker-end="url(#f54r)"/><text x="460" y="188" text-anchor="middle" class="d-ts">repeat until an end-of-text token or a length limit</text></svg><div class="figcap">Generation is a loop. Each pass produces one token, which becomes part of the next input.</div></div>

This loop is **autoregressive generation**: each token the model produces is appended to the input, and the enlarged sequence is fed back in. One pass, one new token - so a 300-token answer takes 300 passes. That is why the KV cache matters.

**In code.** [`CharGPT.generate`](https://github.com/ratulb/chargpt/blob/749c6af5128f75e74367c30d8bde2af187c46438/chargpt.mojo#L655-L743) - the loop that runs the model, samples with `temperature`/`top_k`, and appends.

Training gets its parallelism inside one forward pass, across positions. Generation cannot be parallelized the same way, because each token depends on the last.

**KV cache.** In a given pass, the keys and values of earlier tokens do not change. So they are stored. Each new step computes only the new token's query, key and value, and reuses the cache for the rest. This makes generation fast, and it makes memory the bottleneck: the cache grows with every token.

**In code.** [`KVCache`](https://github.com/ratulb/chargpt/blob/749c6af5128f75e74367c30d8bde2af187c46438/kvcache.mojo#L6-L69) (`append`/`get`/`is_full`) - and `generate_cached` rebuilds a full window instead of evicting, because positions are absolute.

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

Two things to notice. First, the embedding table from [Tokenization]({{ '/tokenization/' | relative_url }}) is almost a third of this model, so vocabulary size is a real cost. Second, parameter count times bytes per parameter gives the memory needed just to hold the weights. At 2 bytes each (fp16), that is about 250 MB here.

<details markdown="block">
<summary>Connecting the dots</summary>

| Direction | Topic | Link |
|---|---|---|
| ← | [RNN and LSTM]({{ '/sequence-models/' | relative_url }}) | Training is parallel across positions, which the RNN could not do. Generation is still one token at a time |
| ← | [Tokenization]({{ '/tokenization/' | relative_url }}) | The embedding table is the first layer and the output layer's twin. Vocabulary size sets both |
| ← | [Attention]({{ '/attention/' | relative_url }}) | Multi-head attention is Attention run *h* times. The causal mask from Attention is what makes decoder-only generation work |
| → | [Diffusion]({{ '/diffusion/' | relative_url }}) | Modern diffusion models use attention layers inside the denoiser, and some use Transformer blocks throughout |
| → | [Agents]({{ '/agents/' | relative_url }}) | A decoder-only LLM is the agent's brain. Its generation loop is the inner step of the agent loop |
| → | [Ops]({{ '/ops-landscape/' | relative_url }}) | Weight memory, KV-cache memory and tokens per request are the quantities LLMOps budgets |
| → | [Post-Training]({{ '/post-training/' | relative_url }}) | A freshly pretrained decoder only continues text. Post-training turns it into an assistant and a reasoner |

</details>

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

