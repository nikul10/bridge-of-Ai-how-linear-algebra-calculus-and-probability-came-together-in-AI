# Chapter 5 · The Training Loop

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 1 · Learning setup**

## 1. Why it matters in AI

A housing office has a particularly simple rent calculator. Type in 30 square meters and it says 800 dollars a month. Type in 70 and it still says 800. The calculator has two adjustable numbers, a starting rent and a rate for extra space. Someone set the rate to zero.

Here are the same five invented training leases we used in Chapter 4. **Training** means using examples to adjust a prediction rule. The last row tells us how far the calculator missed, with a plus sign when it quoted too little.

| Apartment | A | B | C | D | E |
|:--|--:|--:|--:|--:|--:|
| Area in square meters | 30 | 40 | 50 | 60 | 70 |
| Monthly rent in dollars | 700 | 760 | 860 | 1,000 | 1,180 |
| Actual minus quoted | −100 | −40 | +60 | +200 | +380 |

Should we raise every quote by ten dollars? That would improve the last three estimates and make the quotes for the first two even less accurate. Should we raise the rate for extra space? By how much? Can the computer decide what to do from these five mistakes alone?

A **training loop** repeats a sequence of actions. Make predictions, measure the errors, work out which changes would help, then change the adjustable numbers. The next round starts with the revised rule. This chapter follows the very first adjustment all the way from signed leases to two new numbers.

### A real use of repeated adjustments

In [LeCun and colleagues’ 1989 study of handwritten ZIP codes](https://doi.org/10.1162/neco.1989.1.4.541), a computer learned to recognize handwritten digits. An image supplied the inputs and the correct digit supplied the answer. Many adjustable numbers contributed to the decision. Training used derivatives, measures of how an output responds to small changes, to assign responsibility for errors to those numbers.

We will have just two numbers to adjust. That lets us audit the whole calculation by hand. Later, the same sequence will organize the training of a system that predicts the next piece of text.

> **Our test of success.** Chapter 4 found the best straight line by solving equations. Hide that answer from the training code. Can we recover its prediction of 960 dollars for 55 square meters, and explain every move along the way?

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 A line with a convenient starting point

A **feature** is an input we know at prediction time. Our feature $x$ is floor area in square meters. The **label** $y$ is the signed rent in dollars per month. A **model** is a rule that uses features to make a **prediction**, written $\hat y$ and read “y hat.” Its adjustable numbers are **parameters**.

In Chapter 4 the line was $\hat y=b+wx$. The intercept $b$ is the quote at area zero. The slope $w$ is the change in the quote per extra square meter. Today we measure from 50 square meters, the mean training area, in steps of ten square meters. Call this new feature $z$.

$$
z=\frac{x-50}{10},\qquad 10z=x-50,\qquad x=50+10z.
$$

For areas of 30, 40, 50, 60 and 70, the new values are $-2,-1,0,1,2$. Negative $z$ simply means smaller than the reference apartment. Substitute the last expression for $x$ into the old line.

$$
\begin{aligned}
\hat y&=b+w(50+10z)\\
&=b+50w+10wz\\
&=(b+50w)+(10w)z\\
&=a+cz.
\end{aligned}
$$

Here $a=b+50w$ is the quote at 50 square meters. The coefficient $c=10w$ is the increase in the quote per extra ten square meters. We can also go back. Divide $c=10w$ by 10, then substitute into $b=a-50w$.

$$
w=c/10,\qquad b=a-50(c/10)=a-5c.
$$

| Line | $b$ | $w$ | $a$ | $c$ | Quote at 55 |
|:--|--:|--:|--:|--:|--:|
| Starting rule | 800 | 0 | 800 | 0 | 800 |
| Chapter 4 fit | 300 | 12 | 900 | 120 | 960 |

At 55, $z=(55-50)/10=0.5$. The second row gives $900+120(0.5)=960$. The two ways of writing a line always agree on its predictions. We will see why a learning step can behave very differently in the two descriptions.

<!-- page -->

### 2.2 Adding errors and keeping their signs

Use $i$ to identify a row and $n$ for the number of rows. The **residual** $e_i=y_i-\hat y_i$ is the label minus the prediction. A positive residual calls for a higher quote on that row. The symbol $\sum$ means add and a bar means average. For the five starting quotes,

$$
\begin{aligned}
\sum_{i=1}^5 e_i&=-100-40+60+200+380=500,\\
\bar e&=\frac{1}{5}\sum_{i=1}^5 e_i=500/5=100.
\end{aligned}
$$

The average tells us which way to shift all the quotes. It can hide large individual errors. For instance, $-100$ and $100$ have mean zero. Squaring them gives $10{,}000$ apiece. We will use squared errors to score the line and signed errors to change it.

### 2.3 A derivative from a small change

For a function $f$ of one number $u$, a **derivative** $f'(u)$ is the limiting ratio of change in output to change in input as the input change tends to zero. A **limit** is the value approached. Take $f(u)=u^2/2$. For a nonzero change $h$,

$$
\begin{aligned}
\frac{f(u+h)-f(u)}{h}
&=\frac{(u+h)^2-u^2}{2h}\\
&=\frac{u^2+2uh+h^2-u^2}{2h}\\
&=\frac{h(2u+h)}{2h}=u+h/2.
\end{aligned}
$$

As $h$ tends to zero, the answer approaches $u$. Thus $f'(u)=u$. The factor of one half cancels the two from the square. A **partial derivative** measures the same kind of local change in one argument while all other arguments stay fixed.

### 2.4 Two numbers at a time

A **vector** is an ordered list of numbers. For vectors $\mathbf u=(u_1,u_2)$ and $\mathbf v=(v_1,v_2)$, their **dot product** is $u_1v_1+u_2v_2$. Their sum adds matching entries. Multiplying a vector by a number multiplies every entry. The **squared length** of $\mathbf u$ is its dot product with itself, $u_1^2+u_2^2$. It is positive unless both entries vanish. This fact will explain the direction of a learning step.

<!-- page -->

## 3. Intuition · Two knobs and a rehearsal

Imagine a lighting technician setting up a long stage. One knob brightens every seat equally. A second tilts the light toward one end while dimming the other. Five people sit at different positions with light meters and target readings.

If everyone reports that the stage is too dark, turn up the first knob. If the left is too bright and the right is too dark, turn the second. Someone exactly in the middle can tell you a lot about the first knob and nothing about the second.

The technician collects all five readings **at the same settings**. She decides how far to turn each knob, turns both, and takes a fresh set of readings. A timid adjustment means a long rehearsal. A large one can leave the stage too bright on the very side that was too dark a moment ago.

A **batch** is the group of readings used to decide one change. The **gradient** lists how sensitive the error score is to each knob. A **validation** check uses a separate group to judge the new settings.

![A training batch supplies examples for prediction, error measurement, sensitivities and a simultaneous update. Updated settings can be scored separately on validation leases.](figures/ch05-training-loop.svg)

*Figure 5.1. One trip around the loop changes the line once. Only training examples supply the gradient. The separate check below the loop leaves the line fixed.*

In the housing office, $a$ is the brightness knob and $c$ is the tilt. Apartment C has $z=0$. Its prediction is $a+c(0)=a$, regardless of the tilt. Apartment E has $z=2$. Increasing $c$ by one dollar adds two dollars to E’s prediction. At A the same change subtracts two dollars.

> **Try it mentally.** A is quoted 100 dollars too much. E is quoted 380 too little. Increasing the tilt helps both, even though their errors have opposite signs. Which two numbers should we multiply to capture that agreement?

<!-- page -->

### Watch the line move

The first change raises the quote at the center from 800 to 825 dollars. It also changes the rate for each extra ten square meters from 0 to 60 dollars. We will derive both numbers in Example 2.

![Five observed rents compared with the starting horizontal line at 800, the first updated line through 825 at 50 square meters, and the limiting fit through 900 there.](figures/ch05-changing-lines.svg)

*Figure 5.2. Watch the left endpoint fall even as the middle rises. Each line uses the same five areas.*

Follow the three most informative positions.

| Apartment | $z$ | Before | After one change | Signed rent |
|:--|--:|--:|--:|--:|
| A | $-2$ | 800 | $825-2(60)=705$ | 700 |
| C | $0$ | 800 | $825+0(60)=825$ | 860 |
| E | $2$ | 800 | $825+2(60)=945$ | 1,180 |

A is now within five dollars of its signed rent. It might seem sensible to stop moving that endpoint. But the calculator has only two knobs. If we increase the quote at E while keeping A fixed, we also decide exactly how much the quote at C must change. We cannot set all five quotes independently.

Watch A as training continues. The final fitted line predicts $900-2(120)=660$, farther from A’s actual 700 than the first update was. A good whole-table adjustment can make a particular row worse. The loop needs a rule for judging the trade.

<!-- page -->

## 4. Formal definitions

### 4.1 What does one step measure?

The **training set** consists of $n$ pairs $(z_i,y_i)$. A **batch** $B$ lists the row indices used for one adjustment. Write $m=|B|$ for the number of indices in that batch, with $m\geq1$. A sum marked $i\in B$ uses only the listed rows. For example, if $B$ contains apartments A and E, $m=2$.

At the current settings $(a,c)$, the **forward pass** computes predictions from inputs. The **loss** assigns a numerical penalty to mistakes. Here is our complete choice, including all scaling factors.

$$
\begin{aligned}
\hat y_i&=a+cz_i,\\
e_i&=y_i-a-cz_i,\\
\ell_i&=\tfrac12 e_i^2,\\
L_B(a,c)&=\frac{1}{m}\sum_{i\in B}\ell_i
=\frac{1}{2m}\sum_{i\in B}(y_i-a-cz_i)^2.
\end{aligned}
$$

The letter $\ell$ (lowercase L) denotes a single example’s loss. $L_B$ is the average over the batch. The **training objective** $L$ is the function we want to minimize on all training data. It equals $L_B$ when $B$ includes every training row exactly once.

The **mean squared error**, or MSE, is the average of the squared residuals. We use **half** the MSE. For an unchanged table, dividing the sum of squared errors by a fixed positive number preserves its ordering. If line A has a smaller sum than line B, it still has a smaller score after the division. The minimizing line stays the same. The derivatives change in size.

### 4.2 What tells us which way to move?

The **gradient** is the vector of partial derivatives of a function, in parameter order. The symbol $\nabla$ is read “gradient” here. Our **backward pass** works from the loss back to the two sensitivities

$$
\mathbf g=\nabla L_B(a,c)=(g_a,g_c)
=\left(\frac{\partial L_B}{\partial a},
       \frac{\partial L_B}{\partial c}\right).
$$

A positive $g_a$ means that raising $a$ slightly will raise the loss with $c$ fixed. A negative $g_c$ means that raising $c$ slightly will lower the loss with $a$ fixed. A zero derivative tells us that the corresponding first-order effect, the part proportional to a tiny change, vanishes.

<!-- page -->

### 4.3 The update rule and its clock

An **optimizer** is a rule for changing parameters. **Gradient descent** subtracts a positive multiple of the gradient. That multiplier, the **learning rate** $\eta$ (Greek eta), controls how far we go for a given gradient. We choose it before taking the step. A training choice such as $\eta$ or the intended batch size is a **hyperparameter**.

Let $k$ count completed parameter changes. **Initialization** sets the starting pair $(a_0,c_0)$. Step $k+1$ uses batch $B_k$ and the following sequence.

1. Predict with $(a_k,c_k)$.
2. Compute the loss $L_{B_k}(a_k,c_k)$.
3. Compute both components $(g_a,g_c)$ of its gradient at that same pair.
4. Apply the **update**, replacing the old pair with the new one.

$$
\begin{aligned}
a_{k+1}&=a_k-\eta g_a,\\
c_{k+1}&=c_k-\eta g_c.
\end{aligned}
$$

The loss in step 2 describes the line **before** step 4. To report the loss of the new line, run the forward calculation again. No derivative is needed just to read a score.

### 4.4 Batch, step and epoch

An **epoch** here is one pass through all training records. We **shuffle** by putting them in a random order, then form consecutive groups and keep the shorter final group. A **step** uses one such group and performs one update.

| Method | Rows per step | Steps per epoch with five rows |
|:--|:--|--:|
| Full-batch gradient descent | All five | 1 |
| Mini-batch descent, size two | 2, then 2, then 1 | 3 |
| One-example descent | One at a time | 5 |

**Stochastic** means influenced by randomness. The term **stochastic gradient descent** (SGD) originally describes using a random example for a step and is widely used for random mini-batches too. An optimizer called SGD can also take a full-batch gradient. The rows you supply determine what information it receives.

For a requested batch size $s$, the step count in our scheme is $\lceil n/s\rceil$. The ceiling brackets mean round up to the next integer if needed. For $n=5$ and $s=2$, $5/2=2.5$ rounds up to 3. If you change the batch size, equal epochs can mean very different update counts.

<!-- page -->

### 4.5 Three decisions that happen at different times

A **metric** is a number used to report performance. One example is **mean absolute error** (MAE). If $r$ is the number of examples being evaluated, use the absolute value $|e_i|$, the distance of each residual from zero.

$$
\mathrm{MAE}=\frac{1}{r}\sum_{i=1}^r |y_i-\hat y_i|.
$$

The MAE of rent predictions is in dollars per month. Half MSE is in squared rent units. An office may train with the latter and report the former. A training choice that reduces one can raise the other.

A **checkpoint** is a saved state of a training run. To make predictions with this line we need a copy of $a,c$ and the rule for turning area into $z$. To resume a more complex run exactly we may also need the step number, optimizer memory, current row order and the state of the program that generates random choices.

| Decision | Evidence allowed | What changes |
|:--|:--|:--|
| Which way should the next step go? | Current training batch | Parameter values |
| Which saved line should we keep? | Separate validation examples | Choice of checkpoint |
| How well did the chosen line do? | Untouched test examples | Final report |

The **validation set** helps us make development decisions, including how many steps to keep. The **test set** estimates performance on new examples after those decisions are fixed. Even though we never take a derivative on validation data, our choice of checkpoint can adapt to that set. This is why we keep a separate test set.

### 4.6 When does the loop end?

A **stopping rule** specifies when to quit. We can set a fixed number of epochs, or for a smooth full-training objective stop when the gradient is small enough. **Convergence** of the parameters means their values approach fixed limits as the steps continue. A program can stop long before convergence.

A small gradient on one mini-batch says little about the remaining rows. A tiny parameter change may simply reflect a tiny learning rate. In our mini project we will finish a fixed eight epochs and choose among saved lines using validation MAE. Reaching the end of a run and choosing which line to use are separate decisions.

> **A useful log entry.** Record the epoch, completed updates, rows processed, learning rate, whole-training loss and validation metric. Give the scores the same timestamp by evaluating both on the same saved line.

<!-- page -->

## 5. Deriving the training loop

### 5.1 The sensitivity of the height

Keep the batch fixed for this derivation. Start at $(a,c)$ with residuals $e_i=y_i-a-cz_i$. Increase $a$ by a nonzero amount $h$, leaving $c$ fixed. Each new residual is

$$
y_i-(a+h)-cz_i=(y_i-a-cz_i)-h=e_i-h.
$$

Substitute into the loss and subtract its old value. The difference of the sums is the sum of the differences because both use the same rows.

$$
\begin{aligned}
L_B(a+h,c)-L_B(a,c)
&=\frac{1}{2m}\sum_{i\in B}\big[(e_i-h)^2-e_i^2\big]\\
&=\frac{1}{2m}\sum_{i\in B}
  \big[e_i^2-2he_i+h^2-e_i^2\big]\\
&=\frac{1}{2m}\sum_{i\in B}(-2he_i+h^2)\\
&=\frac{-2h}{2m}\sum_{i\in B} e_i+\frac{mh^2}{2m}\\
&=-\frac{h}{m}\sum_{i\in B}e_i+\frac{h^2}{2}.
\end{aligned}
$$

In the fourth line, the sum of $m$ copies of $h^2$ is $mh^2$. Divide by $h$ while it is nonzero.

$$
\frac{L_B(a+h,c)-L_B(a,c)}{h}
=-\frac{1}{m}\sum_{i\in B}e_i+\frac{h}{2}.
$$

Let $h$ approach zero. Only the last term changes. The result is

$$
g_a=\frac{\partial L_B}{\partial a}
=-\frac{1}{m}\sum_{i\in B}e_i.
$$

**Read the sign.** If the average residual is positive, our quotes are too low on average. The derivative is negative. Subtracting that negative number increases the height. The proposed change $-\eta g_a$ is simply $\eta$ times the average residual.

For the starting quotes, the average residual is 100. A learning rate of $1/4$ would raise the center by $100/4=25$ dollars. We still need to work out the tilt, using the original quotes.

<!-- page -->

### 5.2 The sensitivity of the tilt

Reset to the same $(a,c)$ and now change only $c$ by $h$. The residual changes by an amount that depends on where the apartment sits.

$$
\begin{aligned}
y_i-a-(c+h)z_i
&=y_i-a-cz_i-hz_i\\
&=e_i-hz_i.
\end{aligned}
$$

Repeat the subtraction, keeping the factor $z_i$ inside each row’s calculation.

$$
\begin{aligned}
L_B(a,c+h)-L_B(a,c)
&=\frac{1}{2m}\sum_{i\in B}\big[(e_i-hz_i)^2-e_i^2\big]\\
&=\frac{1}{2m}\sum_{i\in B}
   (e_i^2-2he_i z_i+h^2z_i^2-e_i^2)\\
&=\frac{1}{2m}\sum_{i\in B}(-2he_i z_i+h^2z_i^2)\\
&=-\frac{h}{m}\sum_{i\in B}z_i e_i
  +\frac{h^2}{2m}\sum_{i\in B} z_i^2.
\end{aligned}
$$

Divide by $h$ and then let it approach zero.

$$
\begin{aligned}
\frac{L_B(a,c+h)-L_B(a,c)}{h}
&=-\frac{1}{m}\sum_{i\in B}z_i e_i
 +\frac{h}{2m}\sum_{i\in B}z_i^2,\\
g_c=\frac{\partial L_B}{\partial c}
&=-\frac{1}{m}\sum_{i\in B}z_i e_i.
\end{aligned}
$$

The last term disappears because the batch contains finitely many fixed feature values. The errors alone tell us how to shift the line. To decide the tilt we also need the area paired with each error. At apartment A the product $z_i e_i$ is $(-2)(-100)=200$. At E it is $(2)(380)=760$. Both push $c$ upward. Their signed errors disagreed about a uniform shift yet agreed about the tilt.

### Both updates in residual form

Substitute the two negative averages into the descent rule. The minus signs cancel.

$$
a_{k+1}=a_k+\frac{\eta}{m}\sum_{i\in B_k}e_i,\qquad
c_{k+1}=c_k+\frac{\eta}{m}\sum_{i\in B_k}z_i e_i.
$$

Every $e_i$ on the right uses $a_k,c_k$. If you prefer prediction minus label in code, both sums must instead be subtracted.

<!-- page -->

### 5.3 Why subtract the gradient?

The two derivatives describe changes along separate directions. Will changing both numbers at once help? For a change $u$ in $a$ and $v$ in $c$, let $d_i=u+vz_i$ be the change in prediction on row $i$. Its residual becomes $e_i-d_i$. Write $\Delta L_B$ for the new loss minus the old loss. Expanding as before,

$$
\begin{aligned}
\Delta L_B
&=\frac{1}{2m}\sum_{i\in B}[(e_i-d_i)^2-e_i^2]\\
&=-\frac{1}{m}\sum_{i\in B}e_i d_i
  +\frac{1}{2m}\sum_{i\in B}d_i^2\\
&=-\frac{u}{m}\sum_{i\in B}e_i
  -\frac{v}{m}\sum_{i\in B}z_i e_i
  +\frac{1}{2m}\sum_{i\in B}(u+vz_i)^2\\
&=ug_a+vg_c+\frac{1}{2m}\sum_{i\in B}(u+vz_i)^2.
\end{aligned}
$$

Now choose $u=-\eta g_a$ and $v=-\eta g_c$. The first two terms become $-\eta g_a^2-\eta g_c^2$. Each square in the sum becomes $\eta^2(g_a+z_i g_c)^2$. To see the competition clearly, define two numbers at the old settings.

$$
G=g_a^2+g_c^2,\qquad
H=\frac{1}{m}\sum_{i\in B}(g_a+z_i g_c)^2.
$$

Thus the **exact** change for this line and loss is

$$
\Delta L_B=-\eta G+\frac{\eta^2}{2}H
=\eta\left(-G+\frac{\eta H}{2}\right).
$$

If the gradient is nonzero, $G>0$. The first term helps us and the second can undo the gain. For $H>0$ and $\eta>0$, a strict improvement requires $-G+\eta H/2<0$. Add $G$, multiply by 2 and divide by $H$. The result is $0<\eta<2G/H$. Could $H$ be zero with a nonzero gradient? A sum of squares is zero only when every square is zero. Then $g_a+z_i g_c=0$ for every row. Multiply by $-e_i/m$ and sum.

$$
0=-\frac1m\sum_{i\in B} e_i(g_a+z_i g_c)
=g_a g_a+g_c g_c=G.
$$

The middle equality uses our two derivative formulas. Thus a nonzero gradient always has $H>0$. When both derivatives are zero, the update is zero and every proposed change in the earlier expansion costs a nonnegative amount.

> **Scope of this guarantee.** The calculation compares two lines on the same batch. A decrease there need not be a decrease on other leases. The exact square expansion also depends on our particular model and loss.

<!-- page -->

### 5.4 Turn the five leases into two simple equations

Now use the entire training set. Let an overbar denote the mean over all five apartments. For example, $\overline{zy}$ averages products within rows. It can differ from $\bar z\,\bar y$, the product of the two separate averages.

| Row | $z_i$ | $y_i$ | $z_i^2$ | $z_i y_i$ |
|:--|--:|--:|--:|--:|
| A | $-2$ | 700 | 4 | $-1400$ |
| B | $-1$ | 760 | 1 | $-760$ |
| C | 0 | 860 | 0 | 0 |
| D | 1 | 1,000 | 1 | 1,000 |
| E | 2 | 1,180 | 4 | 2,360 |
| Sum | 0 | 4,500 | 10 | 1,200 |
| Mean | 0 | 900 | 2 | 240 |

Substitute $e_i=y_i-a-cz_i$ into each negative average. Distribute the sums, pulling out quantities constant across rows.

$$
\begin{aligned}
g_a&=-\frac15\sum_{i=1}^5(y_i-a-cz_i)\\
&=-\bar y+a+c\bar z\\
&=-900+a+c(0)=a-900,\\[4pt]
g_c&=-\frac15\sum_{i=1}^5z_i(y_i-a-cz_i)\\
&=-\frac15\sum_{i=1}^5(z_i y_i-az_i-cz_i^2)\\
&=-\overline{zy}+a\bar z+c\overline{z^2}\\
&=-240+a(0)+2c=2(c-120).
\end{aligned}
$$

Centering the input made $\bar z=0$. Now $g_a$ depends only on $a$ and $g_c$ depends only on $c$. For a smaller batch the mean of $z$ may differ from zero. Then the two settings influence each other’s derivatives again.

Setting $g_a=0$ gives $a=900$. Setting $g_c=0$ gives $2c=240$ and hence $c=120$. Both agree with Chapter 4. We will use these numbers to study the loop and to check it. All the loop needs for an update is the batch, the current line and the learning rate.

<!-- page -->

### 5.5 How much error is left to remove?

Write $a_*=900$ and $c_*=120$ for the minimizing pair. The star denotes the optimum. Evaluate the line there.

| Row | Label | $900+120z_i$ | Residual | Square |
|:--|--:|--:|--:|--:|
| A | 700 | 660 | 40 | 1,600 |
| B | 760 | 780 | $-20$ | 400 |
| C | 860 | 900 | $-40$ | 1,600 |
| D | 1,000 | 1,020 | $-20$ | 400 |
| E | 1,180 | 1,140 | 40 | 1,600 |

The minimum training loss $L_*$ is therefore

$$
L_*=\frac{1600+400+1600+400+1600}{2(5)}
=\frac{5600}{10}=560.
$$

Now use the first expansion of Section 5.3, starting **at** the optimum. A move by $u=a-900$ and $v=c-120$ takes us from the optimum to any candidate line. The two gradient components at the starting point are both zero, so

$$
\begin{aligned}
L(a,c)-L_*
&=u(0)+v(0)+\frac{1}{10}\sum_{i=1}^5(u+vz_i)^2\\
&=\frac{1}{10}\sum_{i=1}^5(u^2+2uvz_i+v^2z_i^2)\\
&=\frac{1}{10}\left(5u^2+2uv\sum_i z_i+v^2\sum_i z_i^2\right)\\
&=\frac{5u^2+2uv(0)+10v^2}{10}\\
&=\frac12 u^2+v^2.
\end{aligned}
$$

The **excess training loss** is this difference between the current score and the smallest score any line can attain. Here is the entire loss in one expression.

$$
L(a,c)=560+\tfrac12(a-900)^2+(c-120)^2.
$$

Each square adds a nonnegative amount. The only way to attain 560 is to make both squares zero. If a program reports a full-training half MSE of 500 on these five rows with a single straight line, check the program. It has violated a lower bound we just proved.

<!-- page -->

### 5.6 Which learning rates converge?

Let $u_k=a_k-900$ and $v_k=c_k-120$ be the two signed parameter errors after $k$ full-batch updates. Use the same $\eta$ every time. Substitute the gradients from Section 5.4 into the update and subtract the target value on each side.

$$
\begin{aligned}
u_{k+1}
&=a_{k+1}-900\\
&=a_k-\eta(a_k-900)-900\\
&=(a_k-900)-\eta(a_k-900)=(1-\eta)u_k,\\[4pt]
v_{k+1}
&=c_{k+1}-120\\
&=c_k-2\eta(c_k-120)-120\\
&=(c_k-120)-2\eta(c_k-120)=(1-2\eta)v_k.
\end{aligned}
$$

An equation that gives the next value from a previous value is a **recurrence**. Here the multiplier is constant. With multiplier $q$ and starting error $r_0$, the first three errors are $r_1=qr_0$, $r_2=q(qr_0)=q^2r_0$ and $r_3=q(q^2r_0)=q^3r_0$. If $r_k=q^kr_0$, one more multiplication gives $q^{k+1}r_0$. Thus for every positive step count $k$,

$$
u_k=(1-\eta)^k u_0,\qquad
v_k=(1-2\eta)^k v_0.
$$

For a nonzero initial error to approach zero, the multiplier’s absolute value must be below one. A magnitude below one repeatedly shrinks the distance by the same fraction. Magnitude one preserves it and larger magnitudes increase it. A negative sign swaps sides each step. Solve both inequalities.

$$
\begin{aligned}
-1<1-\eta<1
&\ \Longrightarrow\ -2<-\eta<0
\ \Longrightarrow\ 0<\eta<2,\\
-1<1-2\eta<1
&\ \Longrightarrow\ -2<-2\eta<0
\ \Longrightarrow\ 0<\eta<1.
\end{aligned}
$$

Dividing by a negative number reverses the inequalities. Both conditions hold together for **$0<\eta<1$**. This gives convergence from every starting line on this table with these features and this loss. A parameter that already has zero error stays correct in this full-batch calculation, even if its multiplier would amplify a nonzero error.

<!-- page -->

### 5.7 Crossing the minimum

Start at $c_0=0$, so $v_0=-120$. We can read an entire run from the multiplier $1-2\eta$. Consider three learning rates.

![Slope versus completed updates. Rate 0.25 approaches 120 from below, 0.75 crosses 120 with shrinking errors, and 1.0 alternates between zero and 240.](figures/ch05-learning-rates.svg)

*Figure 5.3. The vertical axis shows the learned rate per ten square meters. The horizontal axis counts updates. The dashed reference is the optimal rate of 120 dollars.*

| $\eta$ | $1-2\eta$ | $c_1$ | $c_2$ | $c_3$ | $c_4$ |
|--:|--:|--:|--:|--:|--:|
| 0.25 | 0.5 | 60 | 90 | 105 | 112.5 |
| 0.75 | $-0.5$ | 180 | 90 | 135 | 112.5 |
| 1.00 | $-1$ | 240 | 0 | 240 | 0 |

For the second row, multiply the initial error of $-120$ by $-0.5$ to get $+60$. Add 120 to get $c_1=180$. The next error is $(-0.5)(60)=-30$, giving $c_2=90$. An **overshoot** is a move past the target. This run overshoots at every step and still converges.

The first two rows have identical squared slope errors at every step because the two multipliers have equal magnitudes. The full losses differ if the starting height is wrong. Its multiplier is $1-\eta$, which equals 0.75 in the first run and 0.25 in the second.

At $\eta=1$ the slope keeps bouncing. For $\eta=1.1$, its multiplier is $1-2(1.1)=-1.2$. The initial slope error of $-120$ becomes $144$ and then $-172.8$. The magnitudes grow. This is **divergence**, a failure to settle in which the distance here grows without bound.

<!-- page -->

### 5.8 Why Chapter 4 had a different step size

Exercise 10 in Chapter 4 kept the line through the mean point $(50,900)$ and varied the slope $w$ in dollars per square meter. It used the sum of squared errors, written $F(w)$. Can a safe rate below $0.001$ there agree with a safe rate below 1 here?

**First change the loss units.** Keep $a=900$ and $c=10w$. Substitute into Section 5.5 and multiply by $2n=10$ to recover the sum.

$$
\begin{aligned}
F(w)&=10\big[560+(10w-120)^2\big]\\
&=5600+10\big[10(w-12)\big]^2\\
&=5600+1000(w-12)^2.
\end{aligned}
$$

For a cost $K(t)=A+D(t-t_*)^2$ with constants $A,D,t_*$ and $D>0$, the derivative follows from Section 2.3. With $r=t-t_*$, a change $h$ gives

$$
\frac{K(t+h)-K(t)}{h}
=D\frac{(r+h)^2-r^2}{h}=D(2r+h).
$$

As $h$ tends to zero this becomes $2D(t-t_*)$. Thus $F'(w)=2000(w-12)$. Dividing $F$ by 10 divides this derivative by 10. With half MSE and the original slope, it is $200(w-12)$.

**Now change the slope units.** With half MSE and $c$, the same cost is $560+(c-120)^2$. Its derivative is $2(c-120)$. The coefficient of the signed parameter error has fallen from 200 to 2. Tenfold scaling of the slope gives a hundredfold change in that coefficient because the cost contains a square.

For a derivative $p(t-t_*)$ with $p>0$, subtract the target after an update to get $(1-\eta p)(t-t_*)$. Solving $-1<1-\eta p<1$ gives $0<\eta p<2$ and then $0<\eta<2/p$.

| Adjustable slope, height at 50 fixed | $p$ | Rate range |
|:--|--:|:--|
| $w$, sum of squared errors | 2,000 | $0<\eta<0.001$ |
| $w$, half MSE | 200 | $0<\eta<0.01$ |
| $c$, half MSE | 2 | $0<\eta<1$ |

Each row describes the same collection of possible lines. A learning rate only has meaning together with the loss, parameter units and update rule.

<!-- page -->

### 5.9 What does a random batch tell us?

Fix a line **before** drawing rows. Let $\mathbf h_i=(-e_i,-z_i e_i)$ be row $i$’s gradient. The full gradient $\mathbf g_{\rm all}$ is the average of these $n$ vectors.

Suppose $I$ is a randomly selected row index. **Uniform sampling** means each index has probability $1/n$. The **expected value** $\mathbb E$ averages possible results with their probabilities as weights. For a vector we do this separately for each entry. Write $\Pr(I=i)$ for the probability of choosing index $i$.

$$
\begin{aligned}
\mathbb E[\mathbf h_I]
&=\sum_{i=1}^n \Pr(I=i)\mathbf h_i\\
&=\sum_{i=1}^n\frac{1}{n}\mathbf h_i
=\frac{1}{n}\sum_{i=1}^n\mathbf h_i=\mathbf g_{\rm all}.
\end{aligned}
$$

Next take a fresh random batch of size $m$ with each position $I_j$ equally likely to contain any index. A uniformly shuffled list supplies such a batch if we take its first $m$ entries. By distributing the weighted average over a sum,

$$
\begin{aligned}
\mathbb E[\mathbf g_B]
&=\mathbb E\left[\frac{1}{m}\sum_{j=1}^m\mathbf h_{I_j}\right]\\
&=\frac{1}{m}\sum_{j=1}^m \mathbb E[\mathbf h_{I_j}]\\
&=\frac{1}{m}\sum_{j=1}^m\mathbf g_{\rm all}
=\frac{m}{m}\mathbf g_{\rm all}=\mathbf g_{\rm all}.
\end{aligned}
$$

An estimate whose expected value equals its target is **unbiased**. This statement concerns the average over possible draws at a fixed line. A particular batch can point in a very different direction. That fluctuation is often called **gradient noise**.

### What changes during a shuffled epoch?

After processing the first group, we have both a changed line and fewer rows left to draw. If only E remains, the next gradient must come from E. Given what we have already seen, it cannot come from A. The argument above does not guarantee that each subsequent gradient, conditional on the preceding steps, averages to the full gradient at the updated line.

There is a second distinction. Computing several gradients at the same line and averaging them by row count can reproduce a full-batch gradient exactly. Updating the line between groups changes what the later gradients measure. We will calculate the difference in Example 4.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — one dial, two readings

A timer always predicts $a$ minutes, regardless of the task. Two observed times are 4 and 10 minutes. Start at $a_0=5$ and use $\eta=1/2$. Can two updates reach the best constant?

**Step 1. Score the starting rule.** With two rows the divisor is $2m=4$. The residuals are $4-5=-1$ and $10-5=5$.

$$
L(5)=\frac{(-1)^2+5^2}{4}=\frac{1+25}{4}=6.5.
$$

**Step 2. Calculate the first move.** The height derivative is the negative of the mean residual.

$$
g_a=-\frac{-1+5}{2}=-2,\qquad
a_1=5-\tfrac12(-2)=6.
$$

The revised predictions are both 6. Recompute the loss from scratch.

$$
L(6)=\frac{(4-6)^2+(10-6)^2}{4}
=\frac{4+16}{4}=5.
$$

**Step 3. Take a second step with fresh residuals.**

$$
\begin{aligned}
g_a&=-[(-2)+4]/2=-1,\\
a_2&=6-\tfrac12(-1)=6.5,\\
L(6.5)&=\frac{(-2.5)^2+3.5^2}{4}
=\frac{6.25+12.25}{4}=4.625.
\end{aligned}
$$

**Step 4. Find the target.** At any $a$ the derivative is $-[(4-a)+(10-a)]/2=-(14-2a)/2=a-7$. The minimum occurs at 7. We can confirm this by expanding the objective.

$$
\begin{aligned}
L(a)&=\frac{16-8a+a^2+100-20a+a^2}{4}\\
&=\frac{2a^2-28a+116}{4}
=\frac{2(a-7)^2+18}{4}\\
&=\tfrac12(a-7)^2+4.5.
\end{aligned}
$$

Two updates have halved the distance twice, from 2 to 1 to 0.5. The answer to the question is no for this starting point and rate. A rate of 1 would move directly from 5 to $5-1(-2)=7$.

<!-- page -->

### Example 2 · Medium — the first full rental update

Take the five leases from Section 1 and initialize $(a_0,c_0)=(800,0)$. Use $\eta=1/4$. Keep both settings unchanged while filling out this table.

| Row | $z_i$ | $y_i$ | $\hat y_i$ | $e_i$ | $z_i e_i$ | $e_i^2$ |
|:--|--:|--:|--:|--:|--:|--:|
| A | $-2$ | 700 | 800 | $-100$ | 200 | 10,000 |
| B | $-1$ | 760 | 800 | $-40$ | 40 | 1,600 |
| C | 0 | 860 | 800 | 60 | 0 | 3,600 |
| D | 1 | 1,000 | 800 | 200 | 200 | 40,000 |
| E | 2 | 1,180 | 800 | 380 | 760 | 144,400 |
| Sum | 0 | 4,500 | 4,000 | 500 | 1,200 | 199,600 |

**Score.** The old half MSE is $199600/(2\times5)=19960$. Dividing by five alone would produce the ordinary MSE of 39,920.

**Differentiate.** Use the last three columns for the loss and the two sensitivities. Both derivatives use the same five predictions.

$$
g_a=-500/5=-100,\qquad g_c=-1200/5=-240.
$$

**Update.** Subtract a quarter of this gradient.

$$
\begin{aligned}
a_1&=800-(1/4)(-100)=800+25=825,\\
c_1&=0-(1/4)(-240)=0+60=60.
\end{aligned}
$$

**Predict again.** At 55 square meters the new quote is $825+60(0.5)=855$. To score the change, return to all five training rows.

| Row | New prediction | New residual | Square |
|:--|--:|--:|--:|
| A | $825-120=705$ | $700-705=-5$ | 25 |
| B | $825-60=765$ | $760-765=-5$ | 25 |
| C | $825$ | $860-825=35$ | 1,225 |
| D | $825+60=885$ | $1000-885=115$ | 13,225 |
| E | $825+120=945$ | $1180-945=235$ | 55,225 |

The squares sum to $25+25+1225+13225+55225=69725$. Divide by 10 to get $6972.5$. That is the loss **after** one step. It belongs beside $(825,60)$ in our log.

<!-- page -->

### Example 2 continued · A second update and a stopping target

Use the new residuals $-5,-5,35,115,235$.

$$
\begin{aligned}
\sum_i e_i&=-5-5+35+115+235=375,\\
\sum_i z_i e_i
&=(-2)(-5)+(-1)(-5)+0(35)+1(115)+2(235)\\
&=10+5+0+115+470=600.
\end{aligned}
$$

The derivatives are now $-375/5=-75$ and $-600/5=-120$. Taking another quarter step gives

$$
a_2=825+75/4=843.75,\qquad c_2=60+120/4=90.
$$

Check the loss with the identity in Section 5.5.

$$
\begin{aligned}
L(a_2,c_2)&=560+\tfrac12(843.75-900)^2+(90-120)^2\\
&=560+\tfrac12(56.25)^2+30^2\\
&=560+1582.03125+900=3042.03125.
\end{aligned}
$$

**How many steps put the 55-square-meter quote within one dollar of the fitted line?** Starting with $u_0=-100$ and $v_0=-120$, Section 5.6 gives $u_k=-100(0.75)^k$ and $v_k=-120(0.5)^k$. The quote at $z=0.5$ differs from 960 by

$$
\begin{aligned}
(a_k+0.5c_k)-(900+0.5\times120)
&=(a_k-900)+0.5(c_k-120)\\
&=-100(0.75)^k-60(0.5)^k.
\end{aligned}
$$

Both terms are negative and shrink in magnitude with every step. Multiply the two starting magnitudes by 0.75 and 0.5 repeatedly. Near the threshold we obtain these rounded values.

| Updates $k$ | $100(0.75)^k$ | $60(0.5)^k$ | Total shortfall |
|--:|--:|--:|--:|
| 15 | 1.33635 | 0.00183 | 1.33818 |
| 16 | 1.00226 | 0.00092 | 1.00318 |
| 17 | 0.75169 | 0.00046 | 0.75215 |

The first qualifying quote occurs after 17 updates. We have bounded its distance to the best training line’s quote. The actual rent of a new 55-square-meter apartment could differ from both quotes by far more than one dollar.

<!-- page -->

### Example 3 · Medium — a bug that the full batch hides

A colleague updates the height, recomputes the residuals, then uses those new residuals to update the tilt. The five-row test passes. Can a smaller batch expose the difference?

Use only D and E from the starting line $(800,0)$. Their $z$ values are 1 and 2. Their residuals are $1000-800=200$ and $1180-800=380$. Keep $\eta=1/4$.

**The specified simultaneous step.** Record the gradient before changing either number.

$$
\begin{aligned}
g_a&=-(200+380)/2=-290,\\
g_c&=-[1(200)+2(380)]/2=-960/2=-480,\\
a_1&=800+290/4=872.5,\\
c_1&=0+480/4=120.
\end{aligned}
$$

**The colleague’s step.** The first update also gives 872.5. While $c$ is still zero the new predictions are now both 872.5. The revised residuals are $127.5$ and $307.5$.

$$
\begin{aligned}
g_c^{\rm revised}
&=-[1(127.5)+2(307.5)]/2\\
&=-(127.5+615)/2=-371.25,\\
c_1^{\rm revised}&=0+371.25/4=92.8125.
\end{aligned}
$$

The two methods differ by $120-92.8125=27.1875$ dollars per ten square meters in one step.

**Why did the first test pass?** Let $\Delta a$ be the change in height, so each revised residual is $e_i-\Delta a$. Let $\bar z_B$ be the mean feature in this batch. The change in the tilt derivative is

$$
\begin{aligned}
g_c^{\rm revised}-g_c
&=-\frac{1}{m}\sum_{i\in B}z_i(e_i-\Delta a)
  +\frac{1}{m}\sum_{i\in B}z_i e_i\\
&=\frac{\Delta a}{m}\sum_{i\in B}z_i=\Delta a\,\bar z_B.
\end{aligned}
$$

For all five rows $\bar z_B=0$, so the bug is invisible. For D and E it is $1.5$, giving $72.5(1.5)=108.75$. Indeed, $-480+108.75=-371.25$. A method that deliberately revises one setting at a time is possible. It implements a different update rule.

<!-- page -->

### Example 4 · Hard — two orders, two different lines

Start at the full-data optimum $(900,120)$. Consider only A and E, which both have residual 40 there. Use $\eta=1/4$. Does processing these two rows together give the same result as taking one step per row?

**One combined batch.** The mean residual is 40 and the mean product is $[(-2)(40)+2(40)]/2=0$. One update gives $(900+40/4,120+0/4)=(910,120)$.

**First A, then E.** For a single row, add $e_i/4$ to $a$ and $z_i e_i/4$ to $c$.

$$
\begin{aligned}
a_1&=900+40/4=910,\\
c_1&=120+(-2)(40)/4=100.
\end{aligned}
$$

Now E is quoted $910+2(100)=1110$. Its residual has changed from 40 to $1180-1110=70$. The second update gives

$$
a_2=910+70/4=927.5,\qquad c_2=100+2(70)/4=135.
$$

**First E, then A.** The first row has the same residual as before but opposite $z$.

$$
a_1=900+40/4=910,\qquad c_1=120+2(40)/4=140.
$$

Now A is quoted $910-2(140)=630$. Its residual is $700-630=70$. The second update gives

$$
a_2=910+70/4=927.5,\qquad c_2=140-2(70)/4=105.
$$

Compare these lines on the complete training table using $L=560+(a-900)^2/2+(c-120)^2$.

| Processing rule | Excess loss calculation | Full loss | Quote at 70 |
|:--|:--|--:|--:|
| Start | $0$ | 560 | 1,140 |
| A and E together | $10^2/2$ | 610 | 1,150 |
| A followed by E | $27.5^2/2+15^2$ | 1,163.125 | 1,197.5 |
| E followed by A | $27.5^2/2+(-15)^2$ | 1,163.125 | 1,137.5 |

The sequential runs processed the same rows and took the same number of steps. The last row decided which side of the optimal slope they landed on. Their equal full losses hide a 60-dollar difference at apartment E. Even at the best full-data line a smaller batch can still move the parameters.

<!-- page -->

### Example 5 · Hard — reconstruct the score from uneven batches

A program cannot fit the whole dataset into memory at once. To score a fixed line it reads two rows at a time. The fifth row forms a batch of one. The program reports a loss of 600 at the Chapter 4 solution. We proved the score is 560. Which calculation went wrong?

**Freeze the line** at $(900,120)$ and partition the rows as A–B, C–D and E. For each group compute the average half squared error and the two negative averages from Section 5.

| Rows | $m$ | Residuals | $L_B$ | $g_a$ | $g_c$ |
|:--|--:|:--|--:|--:|--:|
| A, B | 2 | $40,-20$ | $(1600+400)/4=500$ | $-10$ | 30 |
| C, D | 2 | $-40,-20$ | $(1600+400)/4=500$ | 30 | 10 |
| E | 1 | $40$ | $1600/2=800$ | $-40$ | $-80$ |

For instance, in the first group $g_c=-[(-2)(40)+(-1)(-20)]/2=-(-80+20)/2=30$. In the second it is $-[0(-40)+1(-20)]/2=10$. In the last it is $-2(40)=-80$.

**Find the bug.** Giving each batch equal weight yields $(500+500+800)/3=600$. E gets one third of the total weight and each of the other rows gets only one sixth.

**Rebuild the full average.** Let $B_j$ be group $j$ and $m_j$ its size. Multiplying its average loss by $m_j$ restores the sum for its rows. Because the groups partition the table, each row appears exactly once.

$$
\begin{aligned}
\frac{1}{n}\sum_j m_j L_{B_j}
&=\frac{1}{n}\sum_j m_j\left(\frac{1}{m_j}
  \sum_{i\in B_j}\ell_i\right)\\
&=\frac{1}{n}\sum_{i=1}^n \ell_i=L.
\end{aligned}
$$

The corrected score is $[2(500)+2(500)+1(800)]/5=2800/5=560$. The same weighting restores the gradient.

$$
g_a=\frac{-20+60-40}{5}=0,\qquad
g_c=\frac{60+20-80}{5}=0.
$$

All groups saw the same line. If the program had updated after each batch, even correctly weighting those logged losses would mix measurements of different lines. For an end-of-epoch report, make a fresh pass with the final line held fixed.

<!-- page -->

## 7. Python · From arithmetic to a working loop

### 7.1 NumPy from scratch · One batch

Run the Python blocks in order in one notebook or file. In a fresh Python environment, `python -m pip install numpy torch` installs both libraries. These examples were tested on a CPU with Python 3.12.14, NumPy 2.3.5 and PyTorch 2.16.0. No download of training data is needed.

A NumPy **array** stores numbers in a specified arrangement, its **shape**. A one-dimensional array of five numbers has shape `(5,)`. We use `float64`, a format that stores a number in 64 binary digits. `np.isfinite` rejects infinities and undefined numerical results. The operator `@` between one-dimensional arrays takes a dot product.

In `loss_grad`, `p` holds the two parameters in height, tilt order. `z` and `y` are the current batch. The function receives **no** target values for the parameters.

```python
import numpy as np

x = np.array([30, 40, 50, 60, 70], dtype=np.float64)
y = np.array([700, 760, 860, 1000, 1180], dtype=np.float64)
z = (x - 50.0) / 10.0
start = np.array([800.0, 0.0])

def loss_grad(p, z, y):
    if p.shape != (2,) or z.ndim != 1 or z.shape != y.shape:
        raise ValueError("Expect a pair and aligned vectors")
    if z.size == 0:
        raise ValueError("Empty batch")
    a, c = p
    e = y - (a + c*z)
    loss = (e @ e) / (2 * e.size)
    g = np.array([-e.mean(), -(z @ e) / e.size])
    if not (np.isfinite(loss) and np.isfinite(g).all()):
        raise FloatingPointError("Check data and step size")
    return loss, g

before, g0 = loss_grad(start, z, y)
p1 = start - 0.25 * g0
after, _ = loss_grad(p1, z, y)
np.testing.assert_allclose(g0, [-100, -240])
np.testing.assert_allclose(p1, [825, 60])
print(before, p1.tolist(), after)
```

Expected output

```text
19960.0 [825.0, 60.0] 6972.5
```

`assert_allclose` raises an error if two numerical results disagree beyond an allowed rounding tolerance. The underscore receives a value we will ignore. Both parameters in `p1` came from the same vector `g0`.

<!-- page -->

### 7.2 NumPy · Check the gradient independently

A **finite difference** estimates a derivative from evaluations at nearby inputs. Hold one parameter fixed and move the other by $+h$ and $-h$. Call the varying parameter $t$ and the score $f(t)$. The **central difference** divides the change from the left point to the right point by their separation, $(t+h)-(t-h)=2h$.

For a quadratic $f(t)=A+Bt+Ct^2$ with fixed numbers $A,B,C$, expand both evaluations.

$$
\begin{aligned}
f(t+h)&=A+Bt+Bh+Ct^2+2Cth+Ch^2,\\
f(t-h)&=A+Bt-Bh+Ct^2-2Cth+Ch^2,\\
f(t+h)-f(t-h)&=2Bh+4Cth,\\
\frac{f(t+h)-f(t-h)}{2h}&=B+2Ct.
\end{aligned}
$$

This is exactly the derivative in ideal arithmetic. Computers round, so an extremely small $h$ risks subtracting nearly identical rounded values. Here we use $h=0.001$. Use a separate calculation of the score so the check is independent of our gradient function.

```python
def half_mse(p, z, y):
    return 0.5 * np.mean((p[0] + p[1]*z - y)**2)

def central(p, z, y, h=0.001):
    estimates = []
    for j in range(2):
        step = np.zeros(2)
        step[j] = h
        right = half_mse(p + step, z, y)
        left = half_mse(p - step, z, y)
        estimates.append((right - left) / (2*h))
    return np.array(estimates)

for rows in [slice(None), slice(3, 5)]:
    zb, yb = z[rows], y[rows]
    _, g = loss_grad(start, zb, yb)
    np.testing.assert_allclose(central(start, zb, yb), g,
                               atol=1e-6, rtol=0)
np.testing.assert_allclose(start - 0.25*g, [872.5, 120])
```

`slice(None)` selects all rows. `slice(3, 5)` selects indices 3 and 4, apartments D and E, because Python counts from zero and excludes the upper endpoint. The last assertion checks Example 3. With `rtol=0` the test permits only the stated absolute error `atol`. Here `1e-6` means one millionth.

<!-- page -->

### 7.3 NumPy · Plan the batches

A **permutation** is an ordering of all row indices with none missing or repeated. A **seed** initializes a generator of reproducible, random-looking choices. Create one generator per run. Recreating it from the same seed at the start of every epoch would repeat the first order.

We will generate the batches once and share them with PyTorch. This isolates differences in the update code from differences in the order of examples. Each entry in `plan` is one epoch, represented as a list of index arrays.

```python
def schedule(n, epochs, size, seed=5):
    if min(n, epochs, size) < 1:
        raise ValueError("Counts must be positive")
    rng = np.random.default_rng(seed)
    plan = []
    for _ in range(epochs):
        order = rng.permutation(n)
        batches = [order[j:j+size] for j in range(0, n, size)]
        plan.append(batches)
    return plan

mini = schedule(len(z), epochs=8, size=2)
for batches in mini:
    joined = np.concatenate(batches)
    np.testing.assert_array_equal(np.sort(joined), np.arange(5))

print([rows.tolist() for rows in mini[0]])
print([len(rows) for rows in mini[0]])
```

Expected output with the stated NumPy version

```text
[[4, 3], [1, 2], [0]]
[2, 2, 1]
```

In the first epoch the five indices correspond to E, D, B, C, A. The three slices start at 0, 2 and 4. Python truncates the last slice to the available data, so the last step uses one example. Use the actual length in the denominator.

`np.concatenate` joins the groups, `np.sort` puts the indices in ascending order and `np.arange(5)` gives the expected sequence 0 through 4. This checks coverage separately from order. Repeating an index and losing another one would fail this check even if five examples were still processed.

> **Practical limit.** Precomputing all permutations is convenient for five apartments. With millions of rows, generate and consume one epoch at a time. To replay a result, record the data order, generator settings and software versions as well as the chosen seed.

<!-- page -->

### 7.4 NumPy · Train and save each epoch

The program has two loops. The outer one counts passes through the data. The inner one changes the parameters. A **snapshot** is a copy of the parameter values at one instant. Entry zero in our history is the starting line. Entry $j$ for positive $j$ is the line after epoch $j$.

```python
def fit_np(z, y, start, plan, eta):
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("Rate must be positive and finite")
    p = np.array(start, dtype=np.float64, copy=True)
    loss_grad(p, z, y)  # Check shapes before indexing.
    saved = [p.copy()]
    for batches in plan:
        for rows in batches:
            _, g = loss_grad(p, z[rows], y[rows])
            p -= eta * g
            if not np.isfinite(p).all():
                raise FloatingPointError("Nonfinite update")
        saved.append(p.copy())
    return np.stack(saved)

full = schedule(len(z), epochs=100, size=len(z))
trace = fit_np(z, y, start, full, eta=0.25)
np.testing.assert_allclose(trace[2], [843.75, 90])
for k in [0, 1, 2, 17, 100]:
    a, c = trace[k]
    score = half_mse(trace[k], z, y)
    print(f"{k:3} {a:10.4f} {c:10.4f} {score:12.4f}")
```

Read each row as completed epochs, height, tilt and full-training half MSE. With one batch per epoch, the epoch count is also the update count.

```text
  0   800.0000     0.0000   19960.0000
  1   825.0000    60.0000    6972.5000
  2   843.7500    90.0000    3042.0312
 17   899.2483   119.9991     560.2825
100   900.0000   120.0000     560.0000
```

`p -= eta * g` changes the array in place. Without `copy()`, the saved entries could all point to that same changing array. `np.stack` puts the copies into one table with a row per checkpoint. Printed values are rounded to four decimal places. In particular, the last line looks exact at this precision.

<!-- page -->

### 7.5 NumPy · Test the whole path

A final prediction can look plausible after several incorrect steps. We have a stronger check. From Section 5.6, at rate 0.25 the height error shrinks by a factor of 0.75 per step and the tilt error by a factor of 0.5. Construct the entire expected path separately, using only these factors and the starting errors.

```python
k = np.arange(len(trace))
expected_a = 900.0 - 100.0 * 0.75**k
expected_c = 120.0 - 120.0 * 0.5**k
expected = np.column_stack([expected_a, expected_c])
np.testing.assert_allclose(trace, expected, atol=1e-10, rtol=0)

quotes = trace[:, 0] + 0.5 * trace[:, 1]
first = np.flatnonzero(np.abs(quotes - 960) < 1)[0]
assert first == 17
print(first, round(float(quotes[first]), 4))

a, c = trace[-1]
b, w = a - 5*c, c / 10
np.testing.assert_allclose([b, w], [300, 12], atol=1e-9, rtol=0)
np.testing.assert_allclose(start, [800, 0])
```

Expected output

```text
17 959.2478
```

`np.column_stack` joins equal-length columns into a table. `trace[:, 0]` means the first entry of every row. `np.flatnonzero` lists the positions at which our condition is true, and `[0]` chooses the first. The last check makes sure training left the caller’s starting array untouched.

### See the effect of the learning rate

Use six full steps and the same starting line for each run. The slice `full[:6]` keeps just the first six epochs.

```python
for rate in [0.25, 0.75, 1.0, 1.1]:
    path = fit_np(z, y, start, full[:6], eta=rate)
    print(rate, np.round(path[:, 1], 3).tolist())
```

For rate 1, check that the tilt switches between 0 and 240. For rate 1.1, compare the absolute distances of successive tilts from 120. The code accepts any positive finite rate, including a poor choice. Finiteness alone cannot tell us that a run is converging.

<!-- page -->

### 7.6 PyTorch from scratch · Check the derivatives

A PyTorch **tensor** is an array that can participate in **automatic differentiation**, a procedure that combines known derivatives of simple operations to find derivatives of a larger computation. PyTorch calls its system **autograd**. We will first supply the updates ourselves.

A **computation graph** records how operations produced a value. With `requires_grad=True`, PyTorch tracks operations involving our parameter tensor. Calling `backward()` on the single loss value works back through this record. The resulting partial derivatives accumulate in the parameter’s `.grad` field.

```python
import torch

dtype = torch.float64
tz = torch.tensor(z, dtype=dtype)
ty = torch.tensor(y, dtype=dtype)

def objective(p, z, y):
    if p.shape != (2,) or z.ndim != 1 or z.shape != y.shape:
        raise ValueError("Expect a pair and aligned vectors")
    if z.numel() == 0:
        raise ValueError("Empty batch")
    errors = y - (p[0] + p[1]*z)
    return 0.5 * errors.square().mean()

p = torch.tensor(start, dtype=dtype, requires_grad=True)
loss = objective(p, tz, ty)
loss.backward()
print(loss.item(), p.grad.tolist())
np.testing.assert_allclose(p.grad.numpy(), g0)

with torch.no_grad():
    p -= 0.25 * p.grad
    print(p.tolist(), objective(p, tz, ty).item())
```

Expected output

```text
19960.0 [-100.0, -240.0]
[825.0, 60.0] 6972.5
```

`numel()` counts entries. `.item()` extracts a single Python number. `torch.no_grad()` tells PyTorch to skip recording the arithmetic inside the block. The step changes our parameter values in place. The next forward pass will build a fresh record at those values.

> **Check the scale.** Omitting 0.5 in `objective` doubles both derivatives. It changes the first step from $(825,60)$ to $(850,120)$ at the same learning rate. A surprisingly fast first update can be a scaling mistake.

<!-- page -->

### 7.7 PyTorch · A complete loop with manual updates

Each new call to `backward()` **adds** to existing gradients. For one update per batch we clear the previous values first. Setting `p.grad = None` leaves the field empty for the next backward pass. Never reuse the loss calculated for an old line.

```python
def checked_pair(z, y, start, eta):
    if not np.isfinite(eta) or eta <= 0:
        raise ValueError("Rate must be positive and finite")
    p = torch.tensor(start, dtype=dtype, requires_grad=True)
    with torch.no_grad():
        if not torch.isfinite(objective(p, z, y)):
            raise ValueError("Check starting values and data")
    return p

def fit_manual(z, y, start, plan, eta):
    p = checked_pair(z, y, start, eta)
    saved = [p.detach().clone()]
    for batches in plan:
        for rows in batches:
            idx = torch.as_tensor(rows, dtype=torch.long)
            p.grad = None
            loss = objective(p, z[idx], y[idx])
            loss.backward()
            with torch.no_grad():
                p -= eta * p.grad
                if not torch.isfinite(p).all():
                    raise FloatingPointError("Nonfinite update")
        saved.append(p.detach().clone())
    return torch.stack(saved)

manual = fit_manual(tz, ty, start, full, 0.25)
np.testing.assert_allclose(manual.numpy(), expected,
                           atol=1e-10, rtol=0)
t_quotes = manual[:, 0] + 0.5 * manual[:, 1]
hits = torch.where((t_quotes - 960).abs() < 1)[0]
assert hits[0].item() == 17
print(manual[2].tolist(), hits[0].item())
```

Expected output

```text
[843.75, 90.0] 17
```

`torch.long` is an integer type used here for indices. `torch.where` with just a condition returns matching positions, one index tensor per dimension. We have a one-dimensional vector of quotes, so we take the first index tensor and then the first match.

Why save with two operations? `detach()` gives a tensor separated from the differentiation history but sharing the same storage. `clone()` makes an independent copy of the data. We want each checkpoint to keep its own numbers after later updates. `torch.stack` turns the saved tensors into one table.

<!-- page -->

### 7.8 PyTorch · Let the optimizer apply the same rule

PyTorch’s `torch.optim.SGD` object stores a reference to the parameter and the learning rate, called `lr` in the interface. With its default settings for all other arguments, it applies our subtraction. For this check, pass the same CPU tensors, index groups and starting values as before.

```python
def fit_torch(z, y, start, plan, eta):
    p = checked_pair(z, y, start, eta)
    opt = torch.optim.SGD([p], lr=eta)
    saved = [p.detach().clone()]
    for batches in plan:
        for rows in batches:
            idx = torch.as_tensor(rows, dtype=torch.long)
            opt.zero_grad(set_to_none=True)
            loss = objective(p, z[idx], y[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            opt.step()
            if not torch.isfinite(p).all():
                raise FloatingPointError("Nonfinite update")
        saved.append(p.detach().clone())
    return torch.stack(saved)

for plan in [full, mini]:
    ref = fit_np(z, y, start, plan, 0.25)
    by_hand = fit_manual(tz, ty, start, plan, 0.25)
    by_sgd = fit_torch(tz, ty, start, plan, 0.25)
    for path in [by_hand, by_sgd]:
        np.testing.assert_allclose(path.numpy(), ref,
                                   atol=1e-10, rtol=0)
    print(len(plan), sum(map(len, plan)), ref[1].tolist())
```

The output shows the epoch count, total update count and first saved pair after training starts.

```text
100 100 [825.0, 60.0]
8 24 [888.4375, 85.9375]
```

`zero_grad` clears the old derivatives, `backward` computes the new ones, and `step` changes the parameters. The optimizer has no knowledge of how many leases went into the loss. That choice happened when we selected `rows` and used `mean()`. Each path is checked at every epoch boundary, including those after a one-row final batch.

**What if we forgot to clear the gradient?** After one step it contains $(-100,-240)$. The next backward pass adds $(-75,-120)$ to give $(-175,-360)$. The next line would be $(825+175/4,60+360/4)=(868.75,150)$. Our test against $(843.75,90)$ would fail immediately. Exercise 7 examines when adding gradients on purpose is useful.

<!-- page -->

### 7.9 Read the training record without changing it

Separate measurement from updating. The next block reconstructs the first epoch a batch at a time and then evaluates its **last** line on all five examples. PyTorch can evaluate a saved pair with gradient recording disabled.

```python
mini_path = fit_torch(tz, ty, start, mini, 0.25)
current = start.copy()
for rows in mini[0]:
    _, g = loss_grad(current, z[rows], y[rows])
    current -= 0.25 * g
    print(rows.tolist(), g.tolist(), current.tolist())

np.testing.assert_allclose(current, mini_path[1].numpy())
with torch.no_grad():
    epoch_loss = objective(mini_path[1], tz, ty).item()
print(round(epoch_loss, 4))
np.testing.assert_allclose(epoch_loss, half_mse(current, z, y))
```

Expected output

```text
[4, 3] [-290.0, -480.0] [872.5, 120.0]
[1, 2] [2.5, 3.75] [871.875, 119.0625]
[0] [-66.25, 132.5] [888.4375, 85.9375]
1787.0996
```

**Check the last step manually.** Apartment A has $z=-2$. The preceding line quotes $871.875-2(119.0625)=633.75$. Its residual is $700-633.75=66.25$. The gradients are $-66.25$ and $-(-2)(66.25)=132.5$. Subtract a quarter of each to get

$$
\begin{aligned}
a&=871.875+16.5625=888.4375,\\
c&=119.0625-33.125=85.9375.
\end{aligned}
$$

After seeing just one last row, the tilt dropped by more than 33 dollars. The new full-training loss is

$$
560+\frac{(888.4375-900)^2}{2}+(85.9375-120)^2
=1787.099609375.
$$

For the first full-batch epoch the loss was 6972.5. The mini-batch run has processed the same five examples but taken three steps. Which run would you keep? We need a rule for deciding and evidence on new examples. The project supplies both.

<!-- page -->

## 8. Common mistakes

### The loss moves in the wrong direction

**Subtracting a residual twice.** With $e=y-\hat y$, the derivative for height is $-\bar e$. Subtracting this derivative adds $\eta\bar e$. Test one row with $z=0$ and a label above the quote. A positive learning rate must move the height upward and leave the tilt alone.

**Copying a learning rate across loss definitions.** A sum grows with the number of examples. A mean divides by that number. Log the loss and gradient on a tiny fixed table before and after changing any divisor. Exercise 3 shows how to preserve a step exactly.

**Taking an enormous step in unfamiliar units.** If the first update makes rent explode, inspect the largest feature magnitude and the gradient before blaming the derivative. Compute one new quote by hand. Fit any data-dependent centering or scaling constants on training rows and reuse them unchanged for validation and test.

### The training log looks suspicious

**Labeling a pre-update score with post-update parameters.** Save the step number beside the values that generated the score. Recompute after the update if needed. In Example 2 the lines with scores 19,960 and 6,972.5 are different.

**Averaging the averages.** For a fixed model, weight each batch mean by its number of rows. For a changing model, evaluate the saved line again on the complete table. A single batch can look better simply because its examples were easier.

**Losing old checkpoints.** If every entry equals the last entry, inspect how numbers were saved. Change the current parameters and see whether the first saved copy changes. In PyTorch a detached view can still share storage.

### The code runs, yet implements a different calculation

**Allowing mismatched shapes.** Automatic expansion of dimensions to make array operations possible is called **broadcasting**. A prediction column with shape `(5, 1)` minus a label vector with shape `(5,)` creates a `(5, 5)` table of pairwise differences. Check for equal shapes before subtracting.

**Keeping stale gradients.** Clearing gradients is separate from changing parameters. Unless you deliberately combine derivatives from several groups, clear the previous values before each backward pass. Compute both derivatives before changing either setting.

**Training on the answer key.** A validation score can guide model selection without contributing any derivatives. Once you pick a checkpoint from test performance, that test has become part of development. Retain a separate final assessment.

<!-- page -->

## 9. Ten exercises

Use the model $\hat y=a+cz$, residual $e=y-\hat y$ and half MSE unless a question specifies otherwise. Take simultaneous steps. Keep full precision until reporting a result. The [full solutions](#solutions-to-the-ten-exercises) follow the mini project.

### Easy · Trace one update

**1. Which way should the line turn?** A single apartment has $z=-1$ and $y=710$. Start at $(a,c)=(800,40)$ and take one step with $\eta=0.1$. Compute the prediction, residual, loss, both derivatives, new parameters and new loss. Explain why the two parameters move in opposite directions.

**2. Count steps and score the last batch.** There are 11 training examples, a requested batch size of 4 and three epochs. Keep the short last group. How many updates and row visits occur? At a fixed checkpoint the three batch mean losses in one pass are 9, 4 and 16 in that order. Compute the full mean and the error from giving all batches equal weight. What changes if the last batch is dropped each epoch?

**3. Same step, three loss functions.** At the five-lease starting line the half-MSE gradient is $(-100,-240)$. Find the gradients of ordinary MSE and the sum of squared errors. What learning rate for each gives the same first update as a half-MSE rate of 0.25? If the last batch had only one row, which conversion would depend on its size?

### Medium · Diagnose a run

**4. The quote that jumped.** Keep the five rents but feed in raw areas $x$ using the model $b+wx$. Start at $(b,w)=(800,0)$, the same horizontal line as in Example 2. Compute both derivatives and one step with $\eta=0.25$. Quote 55 square meters. Derive the identity $g_w=50g_a+10g_c$ for the same predictions. Why can equal starting predictions produce such different next lines?

**5. Save the correct line.** Start the five-lease full-batch run at $(800,0)$ with $\eta=0.5$. Save the line after each of three steps. Evaluate the full training loss and the validation MAE at each checkpoint. Validation consists of $(z,y)=(-1,750)$ and $(1,990)$. Which line should a rule minimizing validation MAE keep? Predict at $z=0.5$ with that line. Explain what would happen if you saved only references to the changing parameter array.

**6. A derivative with the right sign.** A program on the D and E batch reports $g_a=-290$ and $g_c=-960$ at $(800,0)$. Keep $a$ fixed. Compute the two batch losses at $c=1$ and $c=-1$ and use a central difference to check the reported tilt derivative. Suggest a likely bug and a batch size that would hide it.

<!-- page -->

### Medium continued · Combine small batches

**7. One update with limited memory.** You want a single simultaneous full-training update, but memory holds at most three leases at once. Process A, B and C together and then D and E, starting at $(800,0)$.

- Compute the mean gradient of each group at that same starting line.
- Derive the weights to use on the two mean losses before calling `backward()` twice, with no gradient clearing between calls.
- Show that the accumulated gradient and one step of size 0.25 reproduce Example 2. What goes wrong if you simply add both mean gradients?

### Hard · Investigate the behavior of the loop

**8. The fastest worst-case rate.** For the five-lease full batch, the signed errors in height and tilt are multiplied by $1-\eta$ and $1-2\eta$. Define the worst contraction factor to be

$$
R(\eta)=\max\{|1-\eta|,\ |1-2\eta|\}.
$$

The maximum chooses the larger number. Find the positive fixed rate that makes $R$ as small as possible. Prove that no other positive rate does better. At that rate, what fraction of the excess training loss remains after one step from any nonoptimal starting line?

**9. Zero average gradient, higher average loss.** At the full-data optimum $(900,120)$, draw one of the five training rows uniformly and take a step with $\eta=1/4$. Make a table of the five possible gradients, parameter changes and excess full-training losses. Compute the expected gradient, expected updated parameters and expected full-training loss. Why can the expected loss rise while the expected parameters stay put?

**10. A third knob.** A parking indicator $t$ equals $-1$ without a parking space and $+1$ with a space. Fit $\hat y=a+cz+dt$ on four new synthetic leases.

| Feature or label | A | B | C | D |
|:--|--:|--:|--:|--:|
| $z$ | $-1$ | $-1$ | 1 | 1 |
| $t$ | $-1$ | 1 | $-1$ | 1 |
| $y$ | 720 | 800 | 920 | 1,000 |

Derive the derivative for $d$ and simplify all three full gradients. Show that a single step of size 1 from $(800,0,0)$ reaches the minimum. Interpret the predicted change when parking is added at fixed area. Finally, suppose the recorded parking feature is replaced by a duplicate of $z$. What can the data still identify, and why does the same rate become risky?

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**Purpose.** Use training errors to improve a model one update at a time. A step changes parameters once. An epoch processes each training row once in our scheme. With $n$ rows, batch size $s$ and a retained short batch, each epoch takes $\lceil n/s\rceil$ steps.

**At the start.** Choose a feature scale, initial parameters, learning rate, batch rule and stopping rule. Keep validation and test examples separate. In our example $z=(x-50)/10$ measures steps of ten square meters from 50. The height $a$ is rent there and $c$ is dollars per extra ten square meters.

**One step.** For a batch $B$ containing $m$ rows, use the same old parameters for every term. The loss is half the mean squared error.

$$
\begin{aligned}
\hat y_i&=a+cz_i,& e_i&=y_i-\hat y_i,\\
L_B&=\frac{1}{2m}\sum_{i\in B}e_i^2,\\
g_a&=-\frac1m\sum_{i\in B}e_i,&
g_c&=-\frac1m\sum_{i\in B}z_i e_i,\\
a_{\rm new}&=a-\eta g_a,& c_{\rm new}&=c-\eta g_c.
\end{aligned}
$$

**Why it works.** For this line and loss the change on the same batch is

$$
-\eta(g_a^2+g_c^2)+\frac{\eta^2}{2m}\sum_{i\in B}(g_a+z_i g_c)^2.
$$

At a nonzero gradient the first term wins for sufficiently small positive steps. A large rate can make the second term dominate. Rescaling inputs or changing the loss divisor changes the useful rate range.

**Implementation.** Clear old gradients, predict, measure the loss, differentiate and take a step. In PyTorch the key calls are `zero_grad`, `backward` and `step`. Copy checkpoints. When reporting after an update, score the new line on a fixed set of examples. Weight batch means by row count.

**Evaluation.** Training rows determine gradients. Validation selects the saved line. Test the frozen choice once. A falling training loss does not guarantee a smaller error on new examples.

> **Five-lease check.** At $(800,0)$ the gradient is $(-100,-240)$. A full step with $\eta=0.25$ gives $(825,60)$ and reduces half MSE from 19,960 to 6,972.5. For these scaled features the full loop converges from every start when $0<\eta<1$. Its limit is $(900,120)$ with loss 560. Mini-batches can move away from that line.

<!-- page -->

### Mini project · Which version should the housing office keep?

**Time budget** · About 30 minutes in the Section 7 notebook. The five training leases are unchanged. The validation and test leases are new, invented for this project. Equal areas can belong to different apartments.

The office wants a rule it can explain as a straight line. A colleague thinks a small batch will learn faster. Another trusts the smooth progress of a full batch. You have enough time for each method to make eight passes over the training data. Your job is to return one saved line and an honest assessment of it.

| Role | Areas in square meters | Monthly rents in dollars |
|:--|:--|:--|
| Training | 30, 40, 50, 60, 70 | 700, 760, 860, 1,000, 1,180 |
| Validation | 35, 45, 55, 65 | 705, 840, 930, 1,090 |
| Test | 32, 48, 63, 68 | Reveal on the scoring page |

### Write down the rules before training

- Use $z=(x-50)/10$, half MSE, $(a_0,c_0)=(800,0)$ and $\eta=0.25$ for both methods.
- Use one batch of five or batches of size two with the singleton retained. Give both runs the same shuffled order each epoch by using `schedule` with seed 5 for each run. Save after each epoch. The starting point is ineligible.
- Select the lowest validation MAE among all 16 candidates. For an exact tie choose the earlier epoch. If still tied, keep the full-batch line.
- Freeze that checkpoint. Do not fit again after choosing it. Reveal the test labels only after writing down its four predictions.

### Hand in a short audit

1. Compute the numbers of row visits and updates in each run. What kind of resource does this comparison hold fixed?
2. Make a table of full-training half MSE and validation MAE at each epoch for each method. Check both parameter histories in PyTorch.
3. Identify the winning epoch and verify its validation score by hand. What would have happened if you had kept only the last pair from each run?
4. Save the winner independently of the training history. Compute its four test predictions, then the individual misses and overall test MAE.
5. Write a recommendation explaining what the experiment tells you about batch size and what it leaves unresolved.

**Pause here to try the project.** The following pages give a worked solution. The test answers appear on the last project page.

<!-- page -->

### Mini project · Run and record both methods

Each arm visits $5\times8=40$ training rows during its updates. The full run makes $1\times8=8$ updates. The mini run makes $3\times8=24$. We have held row visits for updates fixed. That leaves room for different update costs and different elapsed times. We are not timing the extra evaluation passes.

Use the functions and arrays from Section 7. The two calls to `schedule` start from the same seed. A generator draws all eight permutations within each call. Verify that the groups concatenate to the same order in each epoch.

```python
vx = np.array([35., 45., 55., 65.])
vy = np.array([705., 840., 930., 1090.])
vz = (vx - 50) / 10
test_x = np.array([32., 48., 63., 68.])

plans = [schedule(5, 8, size, seed=5) for size in [5, 2]]
for left, right in zip(*plans):
    np.testing.assert_array_equal(np.concatenate(left),
                                  np.concatenate(right))

def predict(p, z):
    return p[0] + p[1]*z

paths = []
scores = []
for plan in plans:
    path = fit_np(z, y, start, plan, 0.25)
    check = fit_torch(tz, ty, start, plan, 0.25)
    np.testing.assert_allclose(path, check.numpy(),
                               atol=1e-10, rtol=0)
    paths.append(path)
    log = []
    for p in path[1:]:
        train_score = half_mse(p, z, y)
        valid_mae = np.abs(vy - predict(p, vz)).mean()
        log.append([train_score, valid_mae])
    scores.append(log)
scores = np.array(scores)
assert scores.shape == (2, 8, 2)
for j in range(8):
    print(j+1, np.round(scores[:, j, :].ravel(), 2).tolist())
```

`zip(*plans)` pairs matching epochs. In `scores`, the first index selects the method, the second the epoch position and the third the metric. The slice `path[1:]` omits initialization. The first score, at index zero, therefore corresponds to epoch one in `path`. The call `ravel()` reads the four numbers for an epoch into a single row.

<!-- page -->

### Mini project · Select a checkpoint

The entries below are rounded for display. Selection uses the stored values. Training losses are in squared rent units. Both validation columns are in dollars per month.

| Epoch | Full loss | Full MAE | Mini loss | Mini MAE |
|--:|--:|--:|--:|--:|
| 1 | 6,972.50 | 81.25 | 1,787.10 | 33.52 |
| 2 | 3,042.03 | 49.38 | 1,165.57 | 33.44 |
| 3 | 1,674.89 | 33.44 | 584.78 | 13.75 |
| 4 | 1,116.81 | 22.89 | 656.88 | **12.42** |
| 5 | 855.63 | 17.18 | 1,244.56 | 36.75 |
| 6 | 721.90 | 14.69 | 971.97 | 34.32 |
| 7 | 649.97 | 14.22 | 653.49 | 14.78 |
| 8 | 610.33 | 13.98 | 1,104.00 | 36.16 |

The mini run wins at epoch 4 after $4\times3=12$ updates. Its training loss actually rose from epoch 3 to 4. If we had saved only the final lines, the full run would win, 13.98 to 36.16. The choice of what to save matters.

Python compares tuples from left to right. Put MAE first, then epoch, then the method index, where 0 means full and 1 means mini. This enforces our tie rules.

```python
candidates = [
    (scores[method, j, 1], j+1, method)
    for method in range(2) for j in range(8)
]
best_mae, epoch, method = min(candidates)
chosen = paths[method][epoch].copy()
assert (epoch, method) == (4, 1)
test_z = (test_x - 50) / 10
locked = predict(chosen, test_z).copy()
print(chosen.round(6).tolist())
print(locked.round(6).tolist())
```

Expected output

```text
[891.565443, 127.830021]
[661.471406, 865.999439, 1057.74447, 1121.659481]
```

Keep `chosen`, the feature transformation and `locked` unchanged through the rest of the project. The four test predictions have now been made without the test rents.

<!-- page -->

### Mini project · Verify by hand before opening the test set

The winning line has $a\approx891.565443$ and $c\approx127.830021$. The symbol $\approx$ means approximately equal. For the first validation apartment, with area 35, the transformed feature is $z=(35-50)/10=-1.5$. Therefore

$$
\begin{aligned}
\hat y&=a-1.5c\\
&\approx891.565443-1.5(127.830021)\\
&=891.565443-191.7450315\\
&=699.8204115.
\end{aligned}
$$

Compare the quote with the observed 705. Its absolute error is about $705-699.820412=5.179588$ dollars. For the other rows use the same height and tilt. The table rounds the full-precision computations to six decimal places.

| Area | $z$ | Quote rule | Prediction | Rent | Absolute error |
|--:|--:|:--|--:|--:|--:|
| 35 | $-1.5$ | $a-1.5c$ | 699.820412 | 705 | 5.179588 |
| 45 | $-0.5$ | $a-0.5c$ | 827.650433 | 840 | 12.349567 |
| 55 | $0.5$ | $a+0.5c$ | 955.480454 | 930 | 25.480454 |
| 65 | $1.5$ | $a+1.5c$ | 1,083.310474 | 1,090 | 6.689526 |

Sum the absolute errors and divide by four.

$$
\begin{aligned}
\mathrm{MAE}_{\rm val}
&\approx\frac{5.179588+12.349567+25.480454+6.689526}{4}\\
&=\frac{49.699135}{4}\approx12.424784.
\end{aligned}
$$

This reproduces the selection score to the displayed precision. Notice that the third lease alone contributes more than half the total absolute error. With only four validation leases, replacing a single one can change the winning epoch.

**Check the locked predictions.** The test areas give $z=-1.8,-0.2,1.3,1.8$. At 32 and 68 square meters the two predictions must average to the height because their $z$ values have opposite signs and equal magnitudes.

$$
\frac{(a-1.8c)+(a+1.8c)}{2}=\frac{2a}{2}=a.
$$

The printed values give $(661.471406+1121.659481)/2=891.5654435$, in agreement up to rounding. This check requires no test labels.

<!-- page -->

### Mini project · Score the frozen choice

The four signed rents are 716, 866, 1,080 and 1,120 dollars. Compare each one with the prediction already recorded. Keep all four leases in the score.

| Area | Prediction | Signed rent | Absolute error |
|--:|--:|--:|--:|
| 32 | 661.471406 | 716 | 54.528594 |
| 48 | 865.999439 | 866 | 0.000561 |
| 63 | 1,057.744470 | 1,080 | 22.255530 |
| 68 | 1,121.659481 | 1,120 | 1.659481 |

At 48 square meters the error is less than one cent. Rounding the quote before scoring would turn this very small error into zero. Compute first and round the report at the end.

$$
\begin{aligned}
\mathrm{MAE}_{\rm test}
&\approx\frac{54.528594+0.000561+22.255530+1.659481}{4}\\
&=\frac{78.444166}{4}\approx19.6110415.
\end{aligned}
$$

```python
test_y = np.array([716., 866., 1080., 1120.])
assert locked.shape == test_y.shape
misses = np.abs(test_y - locked)
np.testing.assert_allclose(best_mae, 12.424783632159233)
np.testing.assert_allclose(misses.mean(), 19.61104142665863)
with torch.no_grad():
    fixed = torch.from_numpy(chosen)
    test_inputs = torch.from_numpy(test_z)
    frozen_quotes = fixed[0] + fixed[1]*test_inputs
    torch_mae = (torch.from_numpy(test_y) - frozen_quotes).abs().mean()
np.testing.assert_allclose(frozen_quotes.numpy(), locked)
np.testing.assert_allclose(torch_mae.item(), misses.mean())
print(round(float(misses.mean()), 2))
```

The program reports **19.61 dollars per month**. The smallest apartment contributes about $54.53/78.44$, or 70 percent, of all the absolute error. The data are too sparse to say whether this is typical for small units.

> **Sample recommendation.** Keep the mini-batch line from epoch 4 for this exercise. It won on the four validation leases and missed by 19.61 dollars per month on average on four fresh leases. The two runs used equal row visits and different update counts. I would repeat the comparison with several training orders and more validation leases, especially smaller homes, before drawing a general conclusion about batch size. Any new selection needs fresh test data for an independent assessment.

The next chapter asks how the line would change if we penalized errors by their size instead of their square, or switched between the two penalties as the error grew.

<!-- page -->

## Solutions to the ten exercises

### 1. Which way should the line turn?

The first quote is $\hat y=800+40(-1)=760$. The rent is 710, so the residual is $e=710-760=-50$. The batch contains one row, giving

$$
L_B=\frac{(-50)^2}{2}=\frac{2500}{2}=1250.
$$

The derivatives are $g_a=-e=50$ and $g_c=-ze=-(-1)(-50)=-50$. Apply both to the original line.

$$
\begin{aligned}
a_1&=800-0.1(50)=795,\\
c_1&=40-0.1(-50)=45,\\
\hat y_{\rm new}&=795+45(-1)=750,\\
e_{\rm new}&=710-750=-40,\\
L_{B,\rm new}&=(-40)^2/2=1600/2=800.
\end{aligned}
$$

Lowering the center by five reduces this quote by five. Increasing the tilt by five also reduces it by five because the apartment is one unit left of the center. The two changes reinforce each other at $z=-1$. At $z=1$ they would cancel.

### 2. Count steps and score the last batch

There are $11=4+4+3$ rows per epoch. Three batches per epoch over three epochs give $3\times3=9$ updates and $3\times11=33$ row visits.

Multiply each mean by its count to get the corresponding loss sum. The correct overall mean and the equally weighted batch average are

$$
\begin{aligned}
L&=\frac{4(9)+4(4)+3(16)}{11}
=\frac{36+16+48}{11}=\frac{100}{11},\\
L_{\rm equal}&=\frac{9+4+16}{3}=\frac{29}{3}.
\end{aligned}
$$

The overstatement is $29/3-100/11=(319-300)/33=19/33$, about 0.576 loss units. The smallest group has the highest mean, so giving it extra weight inflates the score.

Dropping the short group leaves two updates and eight visits per epoch, hence six updates and 24 visits overall. For this fixed ordering the retained mean is $(36+16)/8=6.5$. It omits the batch with the highest mean loss in this pass. The three batch averages cannot tell us which individual rows were hardest. With shuffling, which three rows are omitted can change. A full evaluation should still include all 11.

<!-- page -->

### 3. Same step, three loss functions

Let $S$ be the sum of squared errors and $L$ the half MSE on $m$ examples. The relations are $L=S/(2m)$, $\mathrm{MSE}=2L$ and $S=2mL$. Multiplying a function by a constant multiplies each difference quotient by that constant, so it multiplies the gradient too.

At $m=5$, the gradients are

$$
\begin{aligned}
\nabla L&=(-100,-240),\\
\nabla\mathrm{MSE}&=2(-100,-240)=(-200,-480),\\
\nabla S&=10(-100,-240)=(-1000,-2400).
\end{aligned}
$$

For a gradient multiplied by $q>0$, preserving the update requires $\eta_{\rm new}q=0.25$, hence $\eta_{\rm new}=0.25/q$. Use $0.25/2=0.125$ for MSE and $0.25/10=0.025$ for the sum. Each produces the change $(25,60)$.

The factor between the two means is always 2. Converting to a sum depends on $m$. For a singleton, $2m=2$, so the rate on the sum should become $0.25/2=0.125$ to preserve that batch’s half-MSE step.

### 4. The quote that jumped

At the initial line the residuals are still $-100,-40,60,200,380$. The height derivative is $g_b=-500/5=-100$. Using raw area in the slope derivative gives

$$
\begin{aligned}
\sum_i x_i e_i
&=30(-100)+40(-40)+50(60)+60(200)+70(380)\\
&=-3000-1600+3000+12000+26600=37000,\\
g_w&=-37000/5=-7400.
\end{aligned}
$$

The update gives $b_1=800+100/4=825$ and $w_1=0+7400/4=1850$. At 55 the quote is $825+1850(55)=825+101750=102575$ dollars.

For any common set of predictions, $x_i=50+10z_i$ gives

$$
g_w=-\frac1m\sum_i(50+10z_i)e_i
=50\left(-\frac1m\sum_i e_i\right)
+10\left(-\frac1m\sum_i z_i e_i\right)=50g_a+10g_c.
$$

At the start this is $50(-100)+10(-240)=-7400$. Changing $w$ by one changes the quote at 55 by 55 dollars if $b$ stays fixed. Changing $c$ by one changes that quote by only 0.5 dollars if $a$ stays fixed. Both the derivatives and what a unit parameter step does to predictions have changed.

<!-- page -->

### 5. Save the correct line

With $\eta=0.5$ the height error multiplier is $1-0.5=0.5$, and the tilt error multiplier is $1-2(0.5)=0$. The tilt therefore reaches 120 on the first step and stays there. Starting from $a_0=800$, the height moves halfway to 900 at each step.

$$
\begin{aligned}
a_1&=800+0.5(900-800)=850,\\
a_2&=850+0.5(900-850)=875,\\
a_3&=875+0.5(900-875)=887.5.
\end{aligned}
$$

The full training loss is $560+(a-900)^2/2$ once $c=120$. The validation predictions are $a-120$ and $a+120$.

| Step | Full training loss | Two predictions | Validation MAE |
|--:|:--|:--|:--|
| 1 | $560+50^2/2=1810$ | 730, 970 | $(20+20)/2=20$ |
| 2 | $560+25^2/2=872.5$ | 755, 995 | $(5+5)/2=5$ |
| 3 | $560+12.5^2/2=638.125$ | 767.5, 1,007.5 | $(17.5+17.5)/2=17.5$ |

Keep step 2. At $z=0.5$ the prediction is $875+120(0.5)=935$. The training loss continued down while validation MAE went back up. If all saved entries point to the same array and it is updated in place, the step 2 entry will now read $(887.5,120)$. It would produce 947.5 instead. Saving copies preserves the decision.

### 6. A derivative with the right sign

At $a=800$, D and E have predictions $800+c$ and $800+2c$. With $c=1$, the two residuals are $1000-801=199$ and $1180-802=378$. At $c=-1$, they are $1000-799=201$ and $1180-798=382$. There are two examples, so divide by four.

$$
\begin{aligned}
L_B(800,1)&=(199^2+378^2)/4=(39601+142884)/4=45621.25,\\
L_B(800,-1)&=(201^2+382^2)/4=(40401+145924)/4=46581.25.
\end{aligned}
$$

The central difference is $(45621.25-46581.25)/(1-(-1))=-960/2=-480$. This is exact for a quadratic. The reported $-960$ is the negative **sum** of $ze$ at zero tilt. A missing division by two in the tilt derivative would explain the discrepancy. A batch of one would hide it. The correct height derivative suggests checking the tilt calculation first.

<!-- page -->

### 7. One update with limited memory

Call the first group $P$ and the second $Q$. The first three residuals are $-100,-40,60$. Their sum is $-80$. The three products $ze$ are $200,40,0$, summing to 240. For D and E the residuals sum to $200+380=580$ and the products to $200+760=960$.

$$
\mathbf g_P=(80/3,-240/3)=(80/3,-80),\qquad
\mathbf g_Q=(-580/2,-960/2)=(-290,-480).
$$

The full objective is the sum of the five individual penalties divided by five. Since $3L_P$ and $2L_Q$ restore the two group totals,

$$
L=(3L_P+2L_Q)/5=(3/5)L_P+(2/5)L_Q.
$$

Differentiating a weighted sum gives the same weighted sum of the gradients. This follows by distributing the subtraction and division in each difference quotient over both terms. Thus

$$
\begin{aligned}
\mathbf g&=(3/5)(80/3,-80)+(2/5)(-290,-480)\\
&=(16,-48)+(-116,-192)=(-100,-240).
\end{aligned}
$$

The step is $(800,0)-(1/4)(-100,-240)=(825,60)$. The unweighted sum would be $(80/3-290,-80-480)=(-790/3,-560)$. That gives a step to $(800+790/12,140)$, or approximately $(865.8333,140)$. It both overweights each row of the smaller group and changes the overall scale.

**Code check.** Run after Section 7. This technique is called **gradient accumulation**. Keep the line fixed for both backward passes and apply one combined update.

```python
p = torch.tensor(start, dtype=dtype, requires_grad=True)
opt = torch.optim.SGD([p], lr=0.25)
opt.zero_grad(set_to_none=True)
for group in [slice(0, 3), slice(3, 5)]:
    weight = len(tz[group]) / len(tz)
    part = weight * objective(p, tz[group], ty[group])
    part.backward()
np.testing.assert_allclose(p.grad.numpy(), [-100, -240])
opt.step()
np.testing.assert_allclose(p.detach().numpy(), [825, 60])
```

This demonstration slices a tiny table already in memory. With limited memory, read one group at a time and use the known total of five to calculate its weight. Each call builds a fresh calculation from the same parameters. The old calculation can be released after each backward pass while the derivatives stay in `p.grad`. Clearing that field inside the loop would discard the first group’s contribution.

<!-- page -->

### 8. The fastest worst-case rate

We want the smallest possible value of the **larger** of two magnitudes. A useful place to look is where one error shrinks without changing sign and the other shrinks while reversing sign. Equal magnitudes with opposite signs require

$$
\begin{aligned}
1-\eta&=-(1-2\eta),\\
1-\eta&=-1+2\eta,\\
1+1&=2\eta+\eta,\\
2&=3\eta,\qquad \eta=2/3.
\end{aligned}
$$

Check both multipliers. They are $1-2/3=1/3$ and $1-4/3=-1/3$. Their magnitudes tie at $1/3$. This gives a candidate. To prove it is best, consider all other positive rates.

**Smaller rates.** If $0<\eta<2/3$, then $1-\eta>1-2/3=1/3$. The height error multiplier alone forces $R(\eta)>1/3$.

**Larger rates.** If $\eta>2/3$, then $2\eta>4/3$. Subtract 1 to obtain $2\eta-1>1/3$. In this range $1-2\eta$ is negative, so $|1-2\eta|=2\eta-1>1/3$. The tilt multiplier forces $R(\eta)>1/3$.

This covers every positive rate except $2/3$ itself. The candidate is uniquely best under the stated criterion.

**Translate the result back to loss.** Let $u=a-900$ and $v=c-120$. The excess training loss is $u^2/2+v^2$. At our rate the new signed errors are $u/3$ and $-v/3$. Substitute them.

$$
\begin{aligned}
L_{\rm new}-L_*&=\frac12\left(\frac{u}{3}\right)^2
                  +\left(-\frac{v}{3}\right)^2\\
&=\frac{u^2}{18}+\frac{v^2}{9}\\
&=\frac19\left(\frac{u^2}{2}+v^2\right)
=\frac19(L-L_*).
\end{aligned}
$$

From any nonoptimal starting line the denominator $L-L_*$ is positive. Dividing shows that exactly one ninth of the excess remains. The minimum loss of 560 stays in place. For instance, from the initial loss of 19,960 the next loss is $560+(19960-560)/9\approx2715.56$.

This rate optimizes a worst-case criterion for this full table. If the height were already correct and only the tilt mattered, $\eta=1/2$ would remove that tilt error in one move.

<!-- page -->

### 9. Zero average gradient, higher average loss

At $(900,120)$ the residuals are $40,-20,-40,-20,40$. For a uniformly drawn single row, each possible outcome has probability $1/5$. Its gradient and change in parameters are

$$
\mathbf g_i=(-e_i,-z_i e_i),\qquad
(\Delta a,\Delta c)=-\tfrac14\mathbf g_i=(e_i/4,z_i e_i/4).
$$

Because the start is optimal, the changes are exactly the new signed parameter errors. Section 5.5 gives the resulting excess loss on **all five** leases as $(\Delta a)^2/2+(\Delta c)^2$.

| Row | $\mathbf g_i$ | $(\Delta a,\Delta c)$ | Excess full loss |
|:--|:--|:--|:--|
| A | $(-40,80)$ | $(10,-20)$ | $10^2/2+20^2=450$ |
| B | $(20,-20)$ | $(-5,5)$ | $5^2/2+5^2=37.5$ |
| C | $(40,0)$ | $(-10,0)$ | $10^2/2=50$ |
| D | $(20,20)$ | $(-5,-5)$ | $5^2/2+5^2=37.5$ |
| E | $(-40,-80)$ | $(10,20)$ | $10^2/2+20^2=450$ |

For B, for example, $z=-1$ and $e=-20$. The slope derivative is $-(-1)(-20)=-20$. The slope therefore increases by five. Average the two gradient columns separately.

$$
\begin{aligned}
\mathbb E[g_a]&=(-40+20+40+20-40)/5=0,\\
\mathbb E[g_c]&=(80-20+0+20-80)/5=0.
\end{aligned}
$$

The expected changes equal $-1/4$ times those two averages. The expected new parameters are $(900,120)+(0,0)=(900,120)$. Now average the last column and add back the minimum.

$$
\begin{aligned}
\mathbb E[L_{\rm new}-L_*]
&=(450+37.5+50+37.5+450)/5\\
&=1025/5=205,\\
\mathbb E[L_{\rm new}]&=560+205=765.
\end{aligned}
$$

The opposite changes in tilt from A and E cancel when averaged. Their squared changes are both 400 and add when averaged. Evaluating the loss at the average line gives 560. Averaging the losses of the five possible lines gives 765. This is why a fixed learning rate with randomly selected examples can keep a loop moving even after it finds the best full-data parameters.

<!-- page -->

### 10. A third knob

Let $d$ be the new coefficient and $e_i=y_i-a-cz_i-dt_i$. Changing $d$ by $h$ changes the residual to $e_i-ht_i$. The four-row half MSE divides the sum by eight.

$$
\begin{aligned}
\frac{L(a,c,d+h)-L(a,c,d)}{h}
&=\frac{1}{8h}\sum_{i=1}^4[(e_i-ht_i)^2-e_i^2]\\
&=\frac{1}{8h}\sum_i(-2he_it_i+h^2t_i^2)\\
&=-\frac14\sum_i t_i e_i+\frac{h}{8}\sum_i t_i^2.
\end{aligned}
$$

Let $h$ tend to zero to get $g_d=-\overline{te}$. The same changes in $a$ and $c$ as in Section 5 still give $g_a=-\bar e$ and $g_c=-\overline{ze}$, now with the three-parameter residuals.

Both feature means are zero because each has two entries of each sign. Every square is 1. The four products $z_i t_i$ are $1,-1,-1,1$, with mean zero. Compute the label averages.

$$
\begin{aligned}
\bar y&=(720+800+920+1000)/4=3440/4=860,\\
\overline{zy}&=(-720-800+920+1000)/4=400/4=100,\\
\overline{ty}&=(-720+800-920+1000)/4=160/4=40.
\end{aligned}
$$

Distribute each average across the terms of the residual.

$$
\begin{aligned}
g_a&=-\bar y+a+c\bar z+d\bar t=a-860,\\
g_c&=-\overline{zy}+a\bar z+c\overline{z^2}+d\overline{zt}
=c-100,\\
g_d&=-\overline{ty}+a\bar t+c\overline{zt}+d\overline{t^2}
=d-40.
\end{aligned}
$$

At $(800,0,0)$ the gradient is $(-60,-100,-40)$. Subtract it once with rate 1 to get $(860,100,40)$. The four predictions are

$$
860-100-40=720,\quad 860-100+40=800,
$$

$$
860+100-40=920,\quad 860+100+40=1000.
$$

All residuals vanish. A sum of squares cannot be smaller than zero, so the fit is optimal. At fixed area, adding parking changes the prediction by $40(+1)-40(-1)=80$ dollars. The coding of the two categories spans two units. This fitted difference alone cannot establish the effect of building a parking space.

<!-- page -->

### 10 continued · What if both knobs do the same thing?

Replace the recorded parking feature by a copy of $z$, keeping the four labels fixed. The rule becomes

$$
\hat y=a+cz+dz=a+(c+d)z.
$$

Only the sum $s=c+d$ affects a prediction. Moving one coefficient up by any amount and the other down by the same amount leaves every quote unchanged. The new feature products satisfy $\overline{zt}=\overline{z^2}=1$ and $\overline{ty}=\overline{zy}=100$. Substitution gives

$$
g_a=a-860,\qquad
g_c=c+d-100=s-100,\qquad
g_d=c+d-100=s-100.
$$

The data still determine the best height $a=860$ and total slope $s=100$. We can check directly. At those settings the two predicted values are $860-100=760$ and $860+100=960$, the means of the two rents at each input. Section 6, Example 1 shows why the mean minimizes squared error for a constant prediction. The four residuals are $-40,40,-40,40$, giving minimum loss $4(40^2)/8=800$. There is no information left to separate $c$ from $d$.

For a learning rate $\eta$, both slopes receive the same change. Add their updates.

$$
\begin{aligned}
s_{\rm new}
&=[c-\eta(s-100)]+[d-\eta(s-100)]\\
&=s-2\eta(s-100),\\
s_{\rm new}-100&=(s-100)-2\eta(s-100)\\
&=(1-2\eta)(s-100).
\end{aligned}
$$

At $\eta=1$, the multiplier is $-1$. Starting with both coefficients zero gives $s_0=0$, $s_1=0-2(-100)=200$ and $s_2=200-2(100)=0$. The height reaches 860, but the total slope keeps alternating. A rate of $1/2$ sets the slope multiplier to zero and halves the height error at each step. No rate can recover the missing information about parking.

> **End of Stage 1.** You can now trace a prediction back to its inputs, choose which records may teach the model, solve a line directly and train it by repeated updates. One decision has stayed mostly fixed throughout this chapter. We squared the residuals. Chapter 6 changes that decision and follows its effect from a single unusual rent all the way to the fitted line.
