# Chapter 6 · MSE, MAE, and Huber Loss

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 2 · Losses**

## 1. Why it matters in AI

A tenant asks the housing office for one number. “What should I expect to pay for an apartment like this one?” The office has five recent leases for apartments of the same size. It has no other information about the apartment the tenant will see.

| Lease | A | B | C | D | E |
|:--|--:|--:|--:|--:|--:|
| Original rent | 800 | 850 | 900 | 950 | 1,000 |
| Revised rent | 800 | 850 | 900 | 950 | 2,500 |

These monthly rents in dollars are invented for teaching. Imagine that the office verified the revised figure against the signed contract. It may include services that the other leases exclude. We do not know. The office keeps the record.

Before the revision, 900 dollars looks sensible. Afterward one analyst recommends 1,200 dollars, another recommends 900 and a third suggests 925. Each can prove that their answer makes the smallest possible error under the rule they chose.

A **loss** is a rule for assigning a numerical cost to prediction errors. In this chapter we study three choices. **Mean squared error** (MSE) averages squared misses. **Mean absolute error** (MAE) averages the sizes of misses. **Huber loss** squares small misses and switches to a fixed charge per additional dollar once a miss passes a chosen threshold. We will use a threshold of 200 dollars for the opening puzzle.

### A real example from computer vision

An **object detector** is a program that locates and identifies objects in an image. It may draw a rectangle around a person or a bicycle. Each rectangle is described by numbers that specify its location and size. Training includes comparing proposed corrections to those numbers with the corrections needed to match a labeled rectangle.

Ross Girshick’s [Fast R-CNN](https://arxiv.org/abs/1504.08083) used a loss called **smooth L1** for this part of training. Its formula in that paper is the Huber rule in this chapter with threshold 1. A small error in a box correction receives a quadratic penalty, one proportional to its square. A very large error has a limited effect on the derivative with respect to that correction. Section 7 shows exactly how library settings change the comparison.

> **The decision behind the arithmetic.** One office may want a quote that minimizes the average absolute miss across tenants. Another may need a per-lease figure for estimating total rent across many units. We will see why using the same prediction for both jobs can be costly.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Errors have a direction and a size

A **label** $y_i$ is the observed answer for example $i$. A **prediction** $\hat y_i$ is the answer supplied by the model. Here $i$ runs from 1 through $n$, the number of examples. As in Chapter 5, our **residual** is actual minus predicted.

$$
e_i=y_i-\hat y_i.
$$

At a quote of 900, lease A has residual $800-900=-100$ and revised lease E has residual $2500-900=1600$. The first quote is too high, the second too low.

The **absolute value** $|e|$ of a number $e$ is its distance from zero. The **square** $e^2$ multiplies $e$ by itself. Both discard the direction of the error.

$$
|e|=
\begin{cases}
-e & \text{if } e<0,\\
e & \text{if } e\geq 0.
\end{cases}
$$

For example, $|-100|=100$ and $(-100)^2=10000$. Doubling the miss to 200 doubles the absolute value and multiplies the square by four.

### 2.2 Averages and middle positions

The symbol $\sum$ means add the indicated terms. The **arithmetic mean** $\bar y$ adds all labels and divides by their count. The **median** is a location with at least half of the labels at or below it and at least half at or above it. For an odd count, take the middle entry after sorting.

For the revised leases,

$$
\bar y=\frac{800+850+900+950+2500}{5}=\frac{6000}{5}=1200.
$$

The third of the five sorted rents is 900. It is the median. The largest rent enters the mean with its full value. For the median, its position above the third entry is what matters.

With an even count, every point between the two central entries, including the endpoints, satisfies the median condition. Software often reports their midpoint. For $[800,850,900,950]$, both 850 and 900 are medians by this definition. The midpoint is $(850+900)/2=875$.

> **A useful distinction.** A model that sees the same inputs for every row must issue one common prediction. We will call that prediction $a$. Its best value depends on exactly how the collection of errors is scored.

<!-- page -->

### 2.3 Slopes, derivatives and corners

The **slope** of a straight line is change in height divided by change in horizontal position. The **derivative** of a function $f$ at $t$ is the value approached by this ratio as a nonzero change $h$ shrinks toward zero. We write it as $f'(t)$. For $f(t)=t^2$,

$$
\begin{aligned}
\frac{f(t+h)-f(t)}{h}
&=\frac{(t+h)^2-t^2}{h}\\
&=\frac{t^2+2th+h^2-t^2}{h}\\
&=\frac{h(2t+h)}{h}=2t+h.
\end{aligned}
$$

As $h$ tends to zero, the ratio approaches $2t$. Hence $f'(t)=2t$. Multiplying the function by a constant multiplies the entire ratio by that constant. The derivative of $t^2/2$ is therefore $t$.

What about $f(t)=|t|$ at zero? Here the same ratio is

$$
\frac{|0+h|-|0|}{h}=\frac{|h|}{h}
=\begin{cases}
-1 & \text{if }h<0,\\
+1 & \text{if }h>0.
\end{cases}
$$

A **one-sided derivative** uses changes from just one side. The left and right derivatives at zero disagree. There is no ordinary derivative there. A function can still have its minimum at that corner. Indeed, zero is the smallest possible absolute value.

### 2.4 How a change in prediction reaches the loss

If the label stays fixed and a prediction changes from $a$ to $a+h$, its residual changes from $e=y-a$ to

$$
y-(a+h)=y-a-h=e-h.
$$

Thus increasing a quote by one dollar reduces its signed residual by one dollar. This reversal is the source of a minus sign we will use throughout the chapter.

A **gradient** lists the derivatives of a loss with respect to the adjustable numbers, the **parameters**. Each derivative varies one parameter while holding the others fixed. **Gradient descent** updates each parameter by subtracting its derivative times a positive number, the **learning rate**. For one adjustable quote and loss $L$, the update is $a_{\rm new}=a-\eta L'(a)$, where $\eta$ denotes the rate. At a corner we will need to specify a substitute for the missing derivative.

<!-- page -->

## 3. Intuition · Three ways to pull a marker

Imagine a sliding marker on a long ruler. Each rent is a pin on the ruler. Place the marker at your proposed quote. A pin to the right would like the quote to rise. A pin to the left would like it to fall. How hard should each pin pull?

- **Squared error.** Attach a spring to every pin. Double the distance and a spring pulls twice as hard. One distant pin can move the resting position past most of the others.
- **Absolute error.** Give each pin a cord pulling with the same force at every nonzero distance. The number of pins on each side matters. A pin touching the marker can help balance the others.
- **Huber loss.** Use a spring with a mechanism that limits its tension. It acts like a spring close to the pin. Farther away, its pull reaches a fixed maximum.

The **penalty** is the cost of a miss. Where the derivative exists, the **pull** is the rate at which the cost would fall if we raised the prediction a little. A negative pull favors lowering it. The first diagram shows costs. The second shows pulls.

![Squared, absolute and Huber penalties for residuals from minus three to three. The Huber curve switches from a parabola to straight segments at minus one and one.](figures/ch06-penalties.svg)

*Figure 6.1. The horizontal axis is actual minus predicted. These are unitless examples with Huber threshold 1. Read the vertical scales separately.*

Compare residuals of 2 and 3. Squared cost rises from 4 to 9, a change of 5. Absolute cost rises from 2 to 3, a change of 1. Huber cost rises from 1.5 to 2.5, also a change of 1. Two rules can give different total costs yet charge the same amount for the next unit of error.

> **Read the shape.** A straight outer segment keeps getting higher. Limiting the slope of the penalty still leaves a cost for every extra unit of error.

<!-- page -->

### What the training loop feels

A positive residual means a quote is too low. Raising it should help that example. On the positive side of each plot below, look for how strongly the example asks the model to raise its quote.

![The pull for squared error is twice the residual. The absolute-error pull jumps from minus one to one, with zero selected at zero. The Huber pull follows the residual until it reaches either limit.](figures/ch06-pulls.svg)

*Figure 6.2. Each curve describes one row. A hollow circle marks a value approached from one side. The filled dot at the origin of the middle panel shows a conventional choice at the corner.*

Follow one observation whose residual starts at 3 and shrinks to 0.2.

| Residual | Squared pull | Absolute pull | Huber pull, threshold 1 |
|--:|--:|--:|--:|
| 3 | 6 | 1 | 1 |
| 1 | 2 | 1 | 1 |
| 0.2 | 0.4 | 1 | 0.2 |
| 0 | 0 | 0 chosen | 0 |
| $-0.2$ | $-0.4$ | $-1$ | $-0.2$ |

Near zero the absolute rule keeps pulling with full strength, then abruptly reverses direction as the marker passes the pin. With a fixed step size a program can bounce across the answer. The Huber rule eases off close to the target, while limiting the pull of distant pins.

Do these numbers mean that absolute error is always the best protection against a costly miss? Think of a hospital forecasting demand for beds. The largest shortfalls might be exactly the events a planner cares about. A loss decides how training responds to an error. The consequences of the prediction determine whether that response is appropriate.

### Back to the five leases

The fifth pin moves from 1,000 to 2,500. Under the absolute rule it was to the right of 900 before and it remains to the right afterward. Its direction and strength at 900 do not change. A spring pulls much harder after the move. A spring with a tension limit may pull harder for a while and then stop increasing its pull.

<!-- page -->

## 4. Formal definitions

### 4.1 From one row to a training objective

Let $\ell(e)$ be the loss on one row with residual $e$. The **training objective** is the quantity the fitting procedure tries to minimize. Here it is the arithmetic mean of the $n$ row losses, with every row given equal weight. For a common prediction $a$,

$$
L(a)=\frac{1}{n}\sum_{i=1}^n \ell(e_i),
\qquad e_i=y_i-a.
$$

A **minimizer** $a_*$ is any value with $L(a_*)\leq L(a)$ for every possible $a$. The star marks an optimum. Some objectives have several minimizers. When predictions differ by input, replace $a$ inside the residual by the corresponding prediction $\hat y_i$.

**Mean squared error** uses $\ell_{\rm sq}(e)=e^2$. **Mean absolute error** uses $\ell_{\rm abs}(e)=|e|$. Their objectives are

$$
L_{\rm MSE}=\frac1n\sum_{i=1}^n e_i^2,\qquad
L_{\rm MAE}=\frac1n\sum_{i=1}^n |e_i|.
$$

The **root mean squared error** (RMSE) is the nonnegative square root of the MSE. It is often a useful reporting measure because it shares the units of the label. The square root preserves the order of nonnegative numbers, so the line that minimizes MSE also minimizes RMSE on the same table.

### 4.2 Huber loss

The **threshold** $\delta$ (Greek delta) is a strictly positive number in the units of the residual. Choose it before scoring. The Huber penalty $H_\delta$ uses a different expression on either side of that threshold.

$$
H_\delta(e)=
\begin{cases}
\frac12 e^2 & \text{if } |e|\leq\delta,\\
\delta(|e|-\frac12\delta) & \text{if } |e|>\delta.
\end{cases}
\qquad
L_{\rm H}=\frac1n\sum_{i=1}^n H_\delta(e_i).
$$

The outer expression works on both sides because it uses $|e|$. With $\delta=200$, a miss of 100 costs $100^2/2=5000$. A miss of 300 costs $200(300-100)=40000$. These are in squared rent units. Section 5 derives the subtraction of half the threshold.

We follow the quadratic center and linear tails of Peter Huber’s [1964 paper on estimating a location](https://doi.org/10.1214/aoms/1177703732). A **location** here means one number representing the center of a group of observations.

<!-- page -->

### 4.3 A signed description of the pull

The **sign function** records direction. We use zero for its value at zero. **Clipping** a number to an interval replaces a number outside the interval by its nearest endpoint. Inside the interval the value is unchanged.

$$
\begin{aligned}
\operatorname{sign}(e)&=
\begin{cases}
-1 & e<0,\\
0 & e=0,\\
1 & e>0,
\end{cases}\\[4pt]
\operatorname{clip}(e,-\delta,\delta)&=
\begin{cases}
-\delta & e<-\delta,\\
e & -\delta\leq e\leq\delta,\\
\delta & e>\delta.
\end{cases}
\end{aligned}
$$

Write $\psi(e)$ (Greek psi) for the derivative of the penalty with respect to the **residual** wherever it exists. This is the pull in our analogy. For absolute error at zero we will temporarily choose zero. Section 5 explains the other valid choices.

| Rule | One-row penalty | Pull $\psi(e)$ | Units of the penalty for rent |
|:--|:--|:--|:--|
| MSE | $e^2$ | $2e$ | Dollars squared |
| MAE | $\lvert e\rvert$ | $\operatorname{sign}(e)$ | Dollars |
| Huber | $H_\delta(e)$ | $\operatorname{clip}(e,-\delta,\delta)$ | Dollars squared |

The derivative with respect to the **prediction** has the opposite sign. Chapter 5 used half MSE, whose pull is $e$. Today MSE means the full average of the squares. Its pull is twice as large.

### 4.4 What can we compare?

A **metric** is a number used to judge predictions. A metric may also be the training objective. We can train three different models and judge all three by validation MAE, using examples kept separate for this choice. A lower number then has the same meaning for every candidate.

Comparing a model’s MSE of 900 with another model’s MAE of 25 does not answer which model is better. The units differ. Even MSE and Huber, which share units, charge different amounts for identical mistakes. Fix the question and the scoring rule before comparing predictions.

An **outlier** is a record far from the pattern of other observations. It could be a recording error or a perfectly real case. A **robust** procedure, in the sense we study here, limits how strongly a few extreme labels can change a fitted answer. That property has limits when the inputs themselves are unusual.

<!-- page -->

## 5. Deriving what each loss learns

### 5.1 From the penalty to one update

Start with a common quote $a$. For a single label $y$, let $e=y-a$. Where $\ell$ has a derivative, we can obtain the derivative with respect to $a$ directly. Increase $a$ by $h\ne0$. Put $s=-h$, so $s$ tends to zero as $h$ tends to zero.

$$
\begin{aligned}
\frac{\ell(y-(a+h))-\ell(y-a)}{h}
&=\frac{\ell(e-h)-\ell(e)}{h}\\
&=-\frac{\ell(e+s)-\ell(e)}{s}.
\end{aligned}
$$

The fraction on the right approaches $\ell'(e)$ before the minus sign is applied. The derivative with respect to $a$ is therefore $-\ell'(e)=-\psi(e)$. For a finite table we can subtract and divide term by term.

$$
\frac{L(a+h)-L(a)}{h}
=\frac1n\sum_{i=1}^n
\frac{\ell(e_i-h)-\ell(e_i)}{h}.
$$

Letting $h$ tend to zero gives the derivative and then the descent update.

$$
\begin{aligned}
L'(a)&=-\frac1n\sum_{i=1}^n\psi(e_i),\\
a_{\rm new}
&=a-\eta L'(a)\\
&=a+\frac{\eta}{n}\sum_{i=1}^n\psi(e_i).
\end{aligned}
$$

This expression applies directly when all row derivatives exist. For MAE, a row at zero error needs the special treatment in Section 5.4.

**Three decisions are separate.** The residual tells us how far off a row is. The loss determines its pull. The learning rate scales the combined pull. If the average pull is positive, the update raises the quote.

For example, a quote of 900 on a single rent of 950 has $e=50$. With squared error the pull is $2(50)=100$. With absolute error it is 1. With Huber threshold 200 it is 50. Applying the same numerical learning rate to all three is a choice with very different consequences. We will first solve for the preferred quote without having to choose a learning rate.

<!-- page -->

### 5.2 MSE chooses the arithmetic mean

The derivative of the square is $2e$ by Section 2.3. Substitute it into the average.

$$
\begin{aligned}
L'_{\rm MSE}(a)
&=-\frac2n\sum_{i=1}^n(y_i-a)\\
&=-\frac2n\left(\sum_{i=1}^n y_i-na\right)\\
&=-\frac2n(n\bar y-na)\\
&=-2(\bar y-a)=2(a-\bar y).
\end{aligned}
$$

Making the derivative zero gives $2(a-\bar y)=0$, then $a-\bar y=0$ and $a=\bar y$. Why is this the best value among **all** possible quotes?

Write $y_i-a=(y_i-\bar y)+(\bar y-a)$. Expand each square using $(u+v)^2=u^2+2uv+v^2$. The second term in parentheses is the same in every row.

$$
\begin{aligned}
\sum_i(y_i-a)^2
&=\sum_i[(y_i-\bar y)+(\bar y-a)]^2\\
&=\sum_i(y_i-\bar y)^2
 +2(\bar y-a)\sum_i(y_i-\bar y)
 +n(\bar y-a)^2.
\end{aligned}
$$

The middle sum is $\sum_i y_i-n\bar y=n\bar y-n\bar y=0$. Divide by $n$ and use $(\bar y-a)^2=(a-\bar y)^2$.

$$
L_{\rm MSE}(a)=L_{\rm MSE}(\bar y)+(a-\bar y)^2.
$$

The last square is zero exactly when $a=\bar y$ and positive for every other $a$. We have proved that the minimizer is unique. Moving the quote 30 dollars from the mean costs exactly $30^2=900$ additional squared dollars per row on average, whatever the original spread.

### What does revising one label do?

Suppose one rent increases by $D$ dollars while the other $n-1$ rents stay fixed. The total increases by $D$, so

$$
\bar y_{\rm new}=\frac{n\bar y+D}{n}=\bar y+\frac{D}{n}.
$$

In the opening table $D=2500-1000=1500$ and $n=5$. The mean increases by $1500/5=300$. No matter how large $D$ becomes, the mean keeps taking one fifth of the increase.

<!-- page -->

### 5.3 MAE chooses a median

For a quote below a label, the absolute miss is $y_i-a$. Increasing $a$ by a small $h$ changes that miss by $-h$ as long as the quote stays below the label. Its slope with respect to $a$ is $-1$. Above the label the miss is $a-y_i$ and its slope is $+1$.

At any proposed quote $a$, count the rows.

| Symbol | Label position | Slope just left of $a$ | Slope just right of $a$ |
|:--|:--|--:|--:|
| $B$ | Strictly below the quote | $+1$ | $+1$ |
| $T$ | Tied with the quote | $-1$ | $+1$ |
| $A$ | Strictly above the quote | $-1$ | $-1$ |

The counts satisfy $B+T+A=n$. Add the slopes and divide by $n$. Write $L'_-$ for the left derivative and $L'_+$ for the right derivative of the mean absolute loss.

$$
\begin{aligned}
L'_-(a)&=\frac{B-T-A}{n}
=\frac{B-(n-B)}{n}=\frac{2B-n}{n},\\
L'_+(a)&=\frac{B+T-A}{n}
=\frac{(n-A)-A}{n}=\frac{n-2A}{n}.
\end{aligned}
$$

If the left slope is positive, moving left reduces the cost. If the right slope is negative, moving right reduces it. A minimum therefore needs

$$
\begin{aligned}
L'_-(a)\leq 0 &\ \Longleftrightarrow\ 2B-n\leq0
\ \Longleftrightarrow\ B\leq n/2,\\
L'_+(a)\geq 0 &\ \Longleftrightarrow\ n-2A\geq0
\ \Longleftrightarrow\ A\leq n/2.
\end{aligned}
$$

The double arrow means that either statement implies the other. These conditions also suffice. As the quote moves right across any label, its row’s slope changes from $-1$ to $+1$. No slope ever decreases. Once the slope is nonnegative on the right, moving farther right cannot improve the loss. The corresponding argument applies on the left.

At most half strictly below means at least half at or above. At most half strictly above means at least half at or below. Together these are exactly the definition of a median.

> **A visual check.** With four distinct labels and the quote between the middle two, two rows pull each way. The loss is flat across that whole interval. With five distinct labels there is one middle pin.

<!-- page -->

### 5.4 What a program should do at the corner

A real-valued function $f$ is **convex** when the straight segment joining any two points on its graph lies on or above the graph between them. A bowl with a flat bottom qualifies. So does the V shape of absolute error.

A **subgradient** at input $u$ is a slope $g$ such that the straight line through $(u,f(u))$ with slope $g$ stays at or below the function for every other input $v$. In symbols,

$$
f(v)\geq f(u)+g(v-u)\quad\text{for every }v.
$$

If $g=0$ is available, the right side is just $f(u)$. That proves $u$ is a global minimizer, a point whose value is as small as any value of the function.

For $f(u)=|u|$ and $u=0$ we need $|v|\geq gv$ for all $v$. Check each sign.

- For $v>0$ we need $v\geq gv$. Divide by $v$ to get $1\geq g$.
- For $v<0$ we need $-v\geq gv$. Division by the negative $v$ reverses the inequality, giving $-1\leq g$.
- For $v=0$ both sides are zero.

Every $g$ between $-1$ and $1$ works. For $u>0$ the ordinary slope $+1$ works because $|v|\geq v=|u|+(v-u)$. For $u<0$, $-1$ works because $|v|\geq -v=|u|-(v-u)$. For a prediction $a$ and residual subgradient $p$ at $e=y-a$, compare with a new quote $b$.

$$
|y-b|\geq |y-a|+p[(y-b)-(y-a)]=|y-a|-p(b-a).
$$

Thus $-p$ is a prediction subgradient. Averaging row inequalities gives a valid subgradient for the mean.

### Why choosing zero at every tie can move a median

Take labels $[1,1,4]$ and quote $a=1$. It is the median. For the two ties, many libraries select a prediction subgradient of zero. The last label is above the quote and contributes $-1$. The chosen average is

$$
(0+0-1)/3=-1/3.
$$

Subtracting a positive multiple of this value moves the quote upward. For $0<h<3$ the loss then becomes $[h+h+(3-h)]/3=1+h/3$, which is worse than 1. Yet choosing $1/2$ for each tie would have given $(1/2+1/2-1)/3=0$.

Both choices are valid subgradients. A particular nonzero choice at a corner cannot rule out a minimum. For a single constant quote, sorting and finding the median is an exact solution. For a larger model, expect a fixed-size step to behave differently near a corner than it does on a smooth bowl.

<!-- page -->

### 5.5 Build the Huber penalty from two requirements

We want a penalty that treats opposite errors of equal size alike. Let $t=|e|$ be the nonnegative size of the miss. Start with $t^2/2$ up to a threshold $\delta>0$. Its slope at $t=\delta$ is $\delta$. Beyond the threshold we want a straight line with that same slope, joined with no jump in value.

Write the outer line as $pt+q$, where $p$ is its slope and $q$ its intercept. Matching slopes requires $p=\delta$. Matching heights at the join gives

$$
\begin{aligned}
p\delta+q&=\delta^2/2,\\
\delta\cdot\delta+q&=\delta^2/2,\\
q&=\delta^2/2-\delta^2=-\delta^2/2.
\end{aligned}
$$

Thus the outer line is $\delta t-\delta^2/2=\delta(t-\delta/2)$. Another useful way to write it is

$$
\delta t-\frac{\delta^2}{2}
=\frac{\delta^2}{2}+\delta(t-\delta).
$$

The first term is what we already owe at the threshold. The second adds $\delta$ for each extra unit. Substitute $t=|e|$ and use $|e|^2=e^2$ to recover Section 4.2.

### Differentiate all three regions

When $e<-\delta$, the penalty is $-\delta e-\delta^2/2$. Its slope is $-\delta$. Between $-\delta$ and $\delta$, differentiating $e^2/2$ gives $e$. Above $\delta$, the penalty is $\delta e-\delta^2/2$, with slope $\delta$.

$$
H'_\delta(e)=
\begin{cases}
-\delta & e<-\delta,\\
e & -\delta\leq e\leq\delta,\\
\delta & e>\delta.
\end{cases}
$$

At $e=-\delta$ both neighboring slopes equal $-\delta$. At $e=\delta$ both equal $\delta$. The values at either join are $\delta^2/2$ from either formula. The penalty has a continuous first derivative, meaning that its slope has no jump at the joins. The slope itself changes at rate 1 inside and 0 outside. The second derivative, the derivative of that slope, fails to exist at the two joins.

> **Two different limits.** A single Huber residual can contribute an arbitrarily large cost. The magnitude of its derivative with respect to that row’s prediction can never exceed $\delta$.

<!-- page -->

### 5.6 Huber chooses a balance of clipped residuals

Insert the Huber derivative into Section 5.1. Define the total signed pull $S(a)$ by summing over all labels. For a common quote $a$,

$$
S(a)=\sum_i\operatorname{clip}(y_i-a,-\delta,\delta),
\qquad L'_{\rm H}(a)=-S(a)/n.
$$

A **root** of a function is an input at which its value is zero. We seek a root of $S$. As $a$ increases, each $y_i-a$ decreases. Clipping can leave that number fixed at a boundary or let it decrease. It cannot make it increase. The three pieces of the clipping rule join without jumps. A finite sum of continuous terms stays continuous. Thus $S$ is continuous and nonincreasing.

At the smallest label all residuals are nonnegative. At the largest they are nonpositive. A continuous function going from a nonnegative to a nonpositive value has to take the value zero somewhere between, including the endpoints. Every root is a minimum of the loss. To its left $S\geq0$, so the loss derivative is nonpositive. To its right $S\leq0$, so the derivative is nonnegative. A whole interval of roots is possible.

### Find a root by hand

Split the rows according to a proposed quote. Use $I$ for the indices within the threshold, including equality, $N_+$ for the number more than $\delta$ above the quote and $N_-$ for the number more than $\delta$ below. Let $m$ be the number of indices in $I$.

$$
\begin{aligned}
0=S(a)
&=\sum_{i\in I}(y_i-a)+N_+\delta-N_-\delta\\
&=\sum_{i\in I}y_i-ma+\delta(N_+-N_-),\\
ma&=\sum_{i\in I}y_i+\delta(N_+-N_-).
\end{aligned}
$$

When $m>0$ divide by $m$ to get

$$
a=\frac{\sum_{i\in I}y_i+\delta(N_+-N_-)}{m}.
$$

This is a candidate based on a proposed membership. Check every residual against the threshold after solving. A wrong guess about which rents are inside can give a perfectly computed answer to the wrong equation.

If $m=0$, division is impossible. The total pull is $\delta(N_+-N_-)$. Equal counts give zero throughout the region where these memberships persist. Unequal counts tell us which way to move. Example 2 will exhibit a flat minimum.

<!-- page -->

### 5.7 A guaranteed search for the Huber quote

For many rows, guessing which residuals lie inside the threshold is tedious. **Bisection** repeatedly halves an interval known to contain a solution. Let $l$ be the lower endpoint and $u$ the upper one. Start with the smallest and largest labels. Section 5.6 established $S(l)\geq0$ and $S(u)\leq0$.

Compute the midpoint $b=(l+u)/2$.

1. If $S(b)>0$, the loss is falling there. Every root is to the right, so set $l=b$.
2. If $S(b)<0$, the loss is rising there. Every root is to the left, so set $u=b$.
3. If $S(b)=0$, return $b$. It is a minimizer even if other minimizers exist.

The endpoint signs still hold after either replacement. For example, when we set $l=b$ we have just checked that $S(b)>0$. The upper endpoint is unchanged. Hence the remaining interval still contains a root.

### A bound on the error

Let $W_0=u-l$ be the initial width and $W_k$ the width after $k$ halvings. Keeping the left half gives width $(l+u)/2-l=(u-l)/2$. Keeping the right gives $u-(l+u)/2=(u-l)/2$ too. Therefore

$$
W_1=W_0/2,\quad W_2=W_0/4,\quad
W_k=\frac{W_0}{2^k}.
$$

The midpoint is at most half the current width from a root inside. The largest possible distance is therefore $W_0/2^{k+1}$. For the revised leases $W_0=2500-800=1700$. After 17 halvings the bound is $1700/262144\approx0.006485$ dollars, less than one cent. A **tolerance** is the largest numerical error we are willing to accept. Stop once half the width falls below the tolerance.

This is a guarantee about approximating an optimal quote in exact arithmetic. A computer stores only finitely many digits. Eventually the midpoint can round to an endpoint. In Section 7 we also impose a maximum number of iterations and check for this event.

> **Why the procedure works here.** We have one adjustable number and an ordered interval. The total pull cannot increase as the quote rises. With several adjustable parameters we generally cannot put all possible answers in a single ordered interval.

<!-- page -->

### 5.8 From a common quote to a fitted line

Recall Chapter 5. An area $x_i$ in square meters becomes $z_i=(x_i-50)/10$. A model predicts $a+cz_i$, where $a$ is the quote at 50 square meters and $c$ is the increase for ten extra square meters. Its residual is $e_i=y_i-a-cz_i$.

An increase $h$ in $a$ decreases every residual by $h$, as before. An increase $h$ in $c$ changes the residual by $-hz_i$. For $z_i\ne0$, multiply and divide the difference quotient by $-z_i$.

$$
\frac{\ell(e_i-hz_i)-\ell(e_i)}{h}
=-z_i\frac{\ell(e_i-hz_i)-\ell(e_i)}{-hz_i}.
$$

As $h$ tends to zero, the fraction on the right tends to $\psi(e_i)$ wherever the ordinary derivative exists. When $z_i=0$, changing $c$ cannot change that row’s loss. Its contribution is zero. Averaging gives

$$
g_a=-\frac1n\sum_i\psi(e_i),\qquad
g_c=-\frac1n\sum_i z_i\psi(e_i).
$$

These are the two gradient components. At an MAE tie, choose a valid residual subgradient and use it consistently in both components. To obtain one step of Chapter 5’s loop, subtract $\eta g_a$ from $a$ and $\eta g_c$ from $c$.

### Why a zero pair is enough for these losses

For each of our penalties a line of slope $\psi(e)$ through the point $(e,\ell(e))$ lies below or on the graph. For a square, the gap at another residual $v$ is $v^2-e^2-2e(v-e)=(v-e)^2\geq0$. Section 5.4 proved the claim for absolute value. For Huber, the next page proves it at every residual.

Suppose the parameters change by $u$ and $w$. The new residual $v_i$ is $e_i-u-wz_i$. The row inequality becomes

$$
\ell(v_i)-\ell(e_i)\geq\psi(e_i)(-u-wz_i).
$$

Sum and divide by $n$. The new mean loss minus the old is at least

$$
-u\frac1n\sum_i\psi(e_i)-w\frac1n\sum_i z_i\psi(e_i)
=ug_a+wg_c.
$$

If both components are zero, every possible change costs at least zero extra. This proves global optimality for the line with these losses. It does not make the same promise for an arbitrary model.

<!-- page -->

### 5.9 A short proof for the Huber curve

We want to prove $H_\delta(v)\geq H_\delta(e)+\psi(e)(v-e)$ for every starting residual $e$ and every new residual $v$. There is a useful way to construct all the lines we need at once.

For a number $p$ between $-\delta$ and $\delta$, define the line $T_p(v)=pv-p^2/2$. For a fixed $v$, complete a square in $p$.

$$
\begin{aligned}
T_p(v)
&=\frac{2pv-p^2}{2}\\
&=\frac{v^2-(v^2-2pv+p^2)}{2}\\
&=\frac{v^2}{2}-\frac{(v-p)^2}{2}.
\end{aligned}
$$

The largest value of $T_p(v)$ occurs when $p$ is the allowed number closest to $v$, because that minimizes the subtracted square. Check all three cases.

| Value of $v$ | Closest allowed $p$ | Largest $T_p(v)$ |
|:--|:--|:--|
| $v<-\delta$ | $-\delta$ | $-\delta v-\delta^2/2$ |
| $-\delta\leq v\leq\delta$ | $v$ | $v^2/2$ |
| $v>\delta$ | $\delta$ | $\delta v-\delta^2/2$ |

The last column is precisely $H_\delta(v)$. The maximizing value of $p$ is $\operatorname{clip}(v,-\delta,\delta)$. Thus every allowed line lies on or below the Huber graph.

Now fix $p=\psi(e)=\operatorname{clip}(e,-\delta,\delta)$. This particular line achieves equality at $e$. The inequality at $v$ follows by adding and subtracting $pe$.

$$
\begin{aligned}
H_\delta(v)&\geq pv-p^2/2\\
&=pe-p^2/2+p(v-e)\\
&=H_\delta(e)+\psi(e)(v-e).
\end{aligned}
$$

This closes the proof used on the previous page. It also explains why a bounded slope and a growing penalty fit together. At a large positive residual, the highest allowed slope is $\delta$. Its line keeps rising forever.

**A caution about inputs.** Even though $|\psi(e_i)|\leq\delta$, the absolute contribution to the slope derivative before averaging is $|z_i\psi(e_i)|\leq |z_i|\delta$. An unusual input can have a large effect. Section 6 computes an example.

<!-- page -->

### 5.10 From a sample to future outcomes

What should a model learn if we know the probabilities of possible outcomes? Fix the information available to the model, such as a particular apartment size. Let $Y$ be a **random variable**, a number whose value depends on which outcome occurs. Suppose it can take distinct values $y_1,\ldots,y_J$ with probabilities $p_1,\ldots,p_J$. Each $p_j$ is nonnegative and their sum is 1. Here $j$ indexes possible outcomes and $J$ is their number.

An **expectation** is a probability-weighted average. The mean is $\mu=\mathbb E[Y]=\sum_j p_jy_j$. The **expected loss** $R(a)$ of a quote $a$ is the average cost we anticipate under those probabilities.

$$
R(a)=\mathbb E[\ell(Y-a)]=\sum_{j=1}^J p_j\ell(y_j-a).
$$

**Squared error.** Expand around $\mu$ exactly as in Section 5.2.

$$
\begin{aligned}
R(a)&=\sum_j p_j[(y_j-\mu)+(\mu-a)]^2\\
&=\sum_j p_j(y_j-\mu)^2+
2(\mu-a)\sum_j p_j(y_j-\mu)+(\mu-a)^2\sum_j p_j.
\end{aligned}
$$

The middle sum is $\sum_j p_jy_j-\mu\sum_jp_j=\mu-\mu=0$. The last sum is 1. Thus $R(a)=R(\mu)+(a-\mu)^2$, minimized at $\mu$.

**Absolute error.** Replace row counts divided by $n$ in Section 5.3 by probabilities. Let $p_B,p_T,p_A$ be the probabilities below, at and above $a$. The left slope is $p_B-p_T-p_A=2p_B-1$. The right slope is $p_B+p_T-p_A=1-2p_A$. The minimum requires both $p_B\leq1/2$ and $p_A\leq1/2$. This is the median condition in probability form.

**Huber loss.** Each derivative is multiplied by its probability. Thus $R'(a)=-\sum_j p_j\operatorname{clip}(y_j-a,-\delta,\delta)$. As before, each term in the sum of pulls is nonincreasing in $a$. A zero weighted pull identifies a minimizer.

The probabilities here describe outcomes **given** the available input. The resulting targets are called a **conditional mean**, a **conditional median** or a conditional Huber solution. If the model must use a single straight line across many different areas, it may be unable to reach each area’s preferred target separately. In that case it makes a joint compromise across the inputs.

<!-- page -->

### 5.11 What changes when we change units?

A threshold of 200 dollars is very different from 200 cents. Suppose the same amounts are expressed in smaller units by multiplying all labels and predictions by a positive factor $k$. For dollars to cents, $k=100$. Every residual becomes $ke$. To preserve the same switch point, use the new threshold $k\delta$.

The squared penalty becomes $(ke)^2=k^2e^2$. The absolute penalty becomes $|ke|=k|e|$. For Huber the branch choice is unchanged because $|ke|\leq k\delta$ is equivalent to $|e|\leq\delta$.

For the inner branch,

$$
H_{k\delta}(ke)=\tfrac12(ke)^2=k^2\tfrac12 e^2=k^2 H_\delta(e).
$$

For the outer branch,

$$
\begin{aligned}
H_{k\delta}(ke)
&=k\delta\left(|ke|-\tfrac12 k\delta\right)\\
&=k\delta\left(k|e|-k\delta/2\right)\\
&=k^2\delta\left(|e|-\delta/2\right)=k^2H_\delta(e).
\end{aligned}
$$

The cost of every candidate scales by the same positive factor within a given rule. The winning quote is unchanged after converting back. Forgetting to scale $\delta$ can change the winner.

### What does a very small threshold do?

Consider a fixed nonzero $e$. For $0<\delta<|e|$ the outer rule applies. Divide the penalty by $\delta$.

$$
\frac{H_\delta(e)}{\delta}
=\frac{\delta|e|-\delta^2/2}{\delta}
=|e|-\delta/2.
$$

As $\delta$ tends toward zero through positive values, the **scaled** loss approaches $|e|$. At $e=0$ both sides are already zero for every positive threshold. In contrast, the raw Huber penalty at a fixed $e$ approaches zero because both $\delta|e|$ and $\delta^2/2$ do. At any fixed positive threshold, dividing by $\delta$ leaves the minimizing predictions unchanged but rescales the derivatives.

For a large enough threshold every residual on a fixed finite table falls in the central region. The Huber score then equals **half** MSE. These two facts will help us check the PyTorch functions.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — score the same four predictions

A kitchen predicts preparation times for four orders. The labels in minutes are $[8,12,16,25]$, and the predictions are $[10,12,15,20]$. The manager wants MSE, RMSE, MAE and mean Huber loss with $\delta=2$ minutes.

**First compute signed residuals.** Subtract prediction from label on each row. Preserve the signs for the derivative check.

| Order | Residual $e$ | $e^2$ | $\lvert e\rvert$ | $H_2(e)$ |
|:--|:--|--:|--:|--:|
| A | $8-10=-2$ | 4 | 2 | 2 |
| B | $12-12=0$ | 0 | 0 | 0 |
| C | $16-15=1$ | 1 | 1 | 0.5 |
| D | $25-20=5$ | 25 | 5 | 8 |
| Total | | 30 | 8 | 10.5 |

Order A is exactly at the join. We can compute $(-2)^2/2=2$ or extend the outer formula to the boundary to get $2(2-1)=2$. Order D is beyond the join, so we charge $2(5-1)=8$.

**Now average the columns.** There are four rows.

$$
\begin{aligned}
\mathrm{MSE}&=30/4=7.5\ \text{minutes squared},\\
\mathrm{RMSE}&=\sqrt{7.5}\approx2.74\ \text{minutes},\\
\mathrm{MAE}&=8/4=2\ \text{minutes},\\
L_{\rm H}&=10.5/4=2.625\ \text{minutes squared}.
\end{aligned}
$$

**Which order matters most?** Order D contributes $25/30$, about 83 percent of the squared total, and $5/8$, or 62.5 percent of the absolute total. It pulls the prediction upward under all three losses.

Suppose the kitchen can add the same delay $a$ to every prediction. At $a=0$, Huber pulls are $-2,0,1,2$. The derivative with respect to the delay is $-(-2+0+1+2)/4=-1/4$. Thus a small positive delay helps the Huber objective. A score says how costly these predictions are. A derivative tells us how a particular change would affect that score.

<!-- page -->

### Example 2 · Easy to medium — an interval of correct answers

Two buses took 10 and 22 minutes on the same route. We want one predicted time $a$. Use a Huber threshold of 4 minutes.

**Squared error.** The mean is $(10+22)/2=16$. The residuals are $-6$ and $6$. The minimum MSE is $(36+36)/2=36$ minutes squared. The mean identity from Section 5.2 adds $(a-16)^2$ for any other prediction.

**Absolute error.** For $10\leq a\leq22$, the absolute misses are $a-10$ and $22-a$. Their mean is

$$
\frac{(a-10)+(22-a)}{2}=\frac{12}{2}=6.
$$

Below 10 both pulls are positive. Above 22 both are negative. Every prediction from 10 through 22 minimizes MAE.

**Huber loss.** For the lower observation to exert its maximum downward pull, $10-a\leq-4$, so $a\geq14$. For the higher observation to exert its maximum upward pull, $22-a\geq4$, so $a\leq18$. Throughout $[14,18]$ the two pulls cancel. Below 14 the upward pull wins. Above 18 the downward pull wins.

Substitute the two outer formulas, which agree with the inner one at the joins.

$$
\begin{aligned}
L_{\rm H}(a)
&=\frac{4[(a-10)-2]+4[(22-a)-2]}{2}\\
&=\frac{4(a-12+20-a)}{2}=\frac{4(8)}{2}=16.
\end{aligned}
$$

At $a=13$ the misses are 3 and 9. The score becomes $[3^2/2+4(9-2)]/2=(4.5+28)/2=16.25$, confirming the rise outside the interval.

| Objective | All best predictions in minutes |
|:--|:--|
| MSE | 16 only |
| MAE | 10 through 22 |
| Huber, threshold 4 | 14 through 18 |

A program returning 15 and one returning 17 could both be solving the Huber problem exactly. Check their objective values and total pulls before declaring either implementation wrong. A continuous first derivative does not guarantee one unique answer.

<!-- page -->

### Example 3 · Medium — solve the disputed rent quote

Return to the five leases. Before the revision the total was $800+850+900+950+1000=4500$, so the mean was $4500/5=900$. The median was 900. At 900 the residuals were $-100,-50,0,50,100$. All were inside the threshold of 200 and summed to zero. All three rules agreed.

**Step 1. Replace lease E by 2,500 dollars.** The new total is $4500-1000+2500=6000$. Therefore the MSE quote is $6000/5=1200$. The sorted labels are $800,850,900,950,2500$. The third label is still 900, so the MAE quote is 900.

**Step 2. Test the old quote under Huber.** At 900 the residuals are $-100,-50,0,50,1600$. Clipping to $[-200,200]$ gives

$$
S(900)=-100-50+0+50+200=100.
$$

The total pull is positive. Raise the quote. The largest rent is already well beyond the threshold. Guess that only this rent is outside and that it remains above the quote.

**Step 3. Solve the proposed balance.** Keep the first four residuals as they are and replace the fifth by 200.

$$
\begin{aligned}
0&=(800-a)+(850-a)+(900-a)+(950-a)+200\\
&=800+850+900+950+200-4a\\
&=3700-4a,\\
4a&=3700,\qquad a=3700/4=925.
\end{aligned}
$$

**Step 4. Verify all memberships.** At 925 the signed misses are $-125,-75,-25,25,1575$. The first four have magnitude below 200 and the last is above 200. The actual total pull is

$$
S(925)=-125-75-25+25+200=0.
$$

The guess was consistent. Because the first four pulls decrease as we move through this point, the sum crosses zero here. There can be no other root.

> **Three answers to the same question.** The mean rose by 300 dollars, the median by zero and the Huber quote by 25. For a small increase in the quote the first four pulls each fall by that increase. They need a combined decrease of 100, which explains the move of $100/4=25$.

<!-- page -->

### Example 3 continued · Score every proposed rent

A useful audit scores each candidate under each rule. We can reuse the squared-error identity, but first compute the reference score at the mean of 1,200.

$$
\begin{aligned}
L_{\rm MSE}(1200)
&=\frac{400^2+350^2+300^2+250^2+1300^2}{5}\\
&=\frac{160000+122500+90000+62500+1690000}{5}\\
&=2125000/5=425000.
\end{aligned}
$$

At 900, add $(900-1200)^2=90000$. At 925, add $(925-1200)^2=75625$. This gives 515,000 and 500,625 respectively.

For MAE, sum the sizes of the misses and divide by five.

$$
\begin{aligned}
L_{\rm MAE}(900)&=(100+50+0+50+1600)/5=360,\\
L_{\rm MAE}(925)&=(125+75+25+25+1575)/5=365,\\
L_{\rm MAE}(1200)&=(400+350+300+250+1300)/5=520.
\end{aligned}
$$

For Huber, the outer charge is $200(|e|-100)$. Every residual at the quote of 1,200 falls in that outer region. At the other quotes, only E does. Here are the five contributing penalties.

| Quote | A | B | C | D | E | Sum |
|--:|--:|--:|--:|--:|--:|--:|
| 900 | 5,000 | 1,250 | 0 | 1,250 | 300,000 | 307,500 |
| 925 | 7,812.5 | 2,812.5 | 312.5 | 312.5 | 295,000 | 306,250 |
| 1,200 | 60,000 | 50,000 | 40,000 | 30,000 | 240,000 | 420,000 |

Divide these sums by five. Read down each column below to compare quotes. The lowest entry in each column is highlighted.

| Quote | MSE | MAE | Mean Huber, $\delta=200$ |
|--:|--:|--:|--:|
| 900 | 515,000 | **360** | 61,500 |
| 925 | 500,625 | 365 | **61,250** |
| 1,200 | **425,000** | 520 | 84,000 |

Lease E contributes $295000/306250\approx96.3\%$ of the Huber cost at 925. Yet increasing E by another thousand dollars would leave the fitted quote at 925. A large share of the cost can coexist with a fixed contribution to the derivative.

<!-- page -->

### Example 3 continued · When exactly does the quote stop moving?

Let the fifth rent $r$ rise gradually from 1,000 to 2,500. The first four labels sum to 3,500. The MSE quote is $(3500+r)/5$ and the MAE quote remains 900.

While all five residuals are inside the Huber threshold, the Huber quote equals the mean. The fifth residual at that mean reaches 200 when

$$
\begin{aligned}
r-\frac{3500+r}{5}&=200,\\
5r-3500-r&=1000,\\
4r&=4500,\qquad r=1125.
\end{aligned}
$$

From $r=1000$ to $1125$ the mean rises from 900 to 925. On that entire interval, the first four rents stay within 125 dollars of the mean. Thus none of them reaches the threshold first. For $r\geq1125$, $r-925\geq200$. At 925 the fifth pull remains 200 and the other four still sum to $-200$. The Huber optimum stays at 925.

![The fifth rent increases from 1000 to 2500. The mean rises to 1200. The median stays at 900. The Huber quote follows the mean to 925 at a fifth rent of 1125 and remains there.](figures/ch06-fifth-rent.svg)

*Figure 6.3. A revision to one record. The Huber and MSE quotes coincide until the fifth rent reaches 1,125 dollars. The threshold applies to the gap between the rent and the moving quote.*

This distinction explains why adding 200 to the **original fifth rent** gives the wrong turning point. The comparison is between $r$ and the fitted quote, which itself changes with $r$.

<!-- page -->

### Example 4 · Hard — choose a forecast for a rare delay

Suppose a commute with the same departure time and route takes 20 minutes with probability 0.8, 30 minutes with probability 0.1 and 100 minutes with probability 0.1. The probabilities are given for this example. What single number should a travel app predict?

**Expected squared error.** Its minimizer is the conditional mean.

$$
\mu=0.8(20)+0.1(30)+0.1(100)=16+3+10=29.
$$

**Expected absolute error.** At 20, the probability below is zero and the probability above is $0.1+0.1=0.2$. Both are at most 0.5. Moving even slightly above 20 puts probability at least 0.8 below the quote. The unique median is 20.

**Expected Huber loss with threshold 10 minutes.** Try a prediction $a$ between 20 and 30. The first two residuals have sizes at most 10. The third is at least 70 and has pull 10. Weight the three pulls by their probabilities.

$$
\begin{aligned}
0&=0.8(20-a)+0.1(30-a)+0.1(10)\\
&=16-0.8a+3-0.1a+1\\
&=20-0.9a,\\
a&=20/0.9=200/9\approx22.22.
\end{aligned}
$$

The answer lies between 20 and 30 as assumed. Now compare the mean and median under two different reporting rules.

| Prediction | Expected absolute miss | Expected squared miss |
|--:|:--|:--|
| 20 | $0.8(0)+0.1(10)+0.1(80)=9$ | $0.1(100)+0.1(6400)=650$ |
| 29 | $0.8(9)+0.1(1)+0.1(71)=14.4$ | $0.8(81)+0.1(1)+0.1(5041)=569$ |

The mean gains $650-569=81$ squared minutes, exactly $(29-20)^2$. The median saves $14.4-9=5.4$ minutes of absolute error on average.

**A different question.** A traveler who must arrive on time at least 95 percent of the time needs a time allowance. Thirty minutes covers only $0.8+0.1=0.9$ of trips. The next possible duration is 100, so 100 minutes is the smallest allowance reaching that goal here. None of the three symmetric error rules directly asks for that guarantee.

<!-- page -->

### Example 5 · Hard — one distant input can still turn a line

A **high-leverage** input is one whose position among the features gives it unusual ability to affect a fitted line. Consider an initial model $900+120z$ with $z=(x-50)/10$. The office adds a large apartment with area 150. Use Huber threshold 100.

| Area $x$ | $z$ | Rent | Prediction | $e$ | $\psi(e)$ | $z\psi(e)$ |
|--:|--:|--:|--:|--:|--:|--:|
| 40 | $-1$ | 780 | 780 | 0 | 0 | 0 |
| 50 | 0 | 900 | 900 | 0 | 0 | 0 |
| 60 | 1 | 1,020 | 1,020 | 0 | 0 | 0 |
| 150 | 10 | 2,600 | 2,100 | 500 | 100 | 1,000 |

The large apartment has residual 500. Its pull is capped at 100. But changing $c$ by one dollar changes its prediction by ten dollars. Apply Section 5.8 to all four rows.

$$
g_a=-100/4=-25,\qquad g_c=-1000/4=-250.
$$

At learning rate 0.1, the new settings are

$$
a_1=900-0.1(-25)=902.5,\qquad
c_1=120-0.1(-250)=145.
$$

For the 150-square-meter apartment the quote rises by $2.5+10(25)=252.5$ dollars. The first three quotes, formerly exact, now have residuals

$$
\begin{aligned}
780-(902.5-145)&=22.5,\\
900-902.5&=-2.5,\\
1020-(902.5+145)&=-27.5.
\end{aligned}
$$

**Separate two effects.** If the last rent increased from 2,600 to 6,000, its pull at the original line would remain 100. If instead we moved the row to $z=1$ and chose a label giving the same positive error of 500, its slope contribution before averaging would fall from $10(100)=1000$ to $1(100)=100$.

Huber limits the effect of a large residual on the derivative with respect to a prediction. The multiplier from a feature can still be large. Before trusting the fitted slope, inspect the area distribution and ask whether one line should cover both ordinary apartments and much larger properties.

<!-- page -->

## 7. Python · Implement and check the three losses

### 7.1 NumPy from scratch · Costs and derivatives

Run the Python blocks in order in one file or notebook. In a fresh Python environment, `python -m pip install numpy torch` installs the libraries. These examples were tested on a CPU with Python 3.12.14, NumPy 2.3.5 and PyTorch 2.16.0. We will generate all data here.

A NumPy **array** stores numbers in an ordered shape. We use one-dimensional arrays of matching lengths for labels and predictions. This prevents **broadcasting**, automatic expansion of shapes, from accidentally comparing every label with every prediction. `float64` stores numbers using 64 binary digits. `isfinite` checks for values other than infinities or undefined numbers.

The function returns the mean loss and a vector of its derivatives with respect to individual predictions. Each derivative already contains the factor $1/n$. At a zero MAE residual it returns the zero subgradient.

```python
import numpy as np

def vector(values):
    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or v.size == 0 or not np.isfinite(v).all():
        raise ValueError("Need a nonempty finite vector")
    return v

def check_delta(delta):
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("Threshold must be positive and finite")

def score_grad(y, pred, kind, delta=1.0):
    y, pred = vector(y), vector(pred)
    if y.shape != pred.shape:
        raise ValueError("Need one prediction per label")
    e = y - pred
    t = np.abs(e)
    if kind == "mse":
        costs, pull = e**2, 2*e
    elif kind == "mae":
        costs, pull = t, np.sign(e)
    elif kind == "huber":
        check_delta(delta)
        r = np.minimum(t, delta)
        costs = 0.5*r**2 + delta*(t - r)
        pull = np.clip(e, -delta, delta)
    else:
        raise ValueError("Unknown loss")
    return costs.mean(), -pull / y.size
```

For Huber, `r` is the smaller of the miss size and the threshold. Inside, $r=t$ so the second term vanishes. Outside, $r=\delta$ so the total is $\delta^2/2+\delta(t-\delta)$. We square only the inner part.

<!-- page -->

### 7.2 NumPy · Audit the opening example

When every prediction equals $a$, increasing $a$ by one increases every prediction by one. Add the individual prediction derivatives from `score_grad` to obtain the derivative for that shared number. Taking their mean here would divide by the sample count twice.

```python
rents = np.array([800., 850., 900., 950., 2500.])
kinds = ("mse", "mae", "huber")

def constant_score(y, a, kind, delta=1.0):
    if np.ndim(a) != 0:
        raise ValueError("Need one quote")
    pred = np.full(len(y), a, dtype=np.float64)
    value, grad = score_grad(y, pred, kind, delta)
    return value, grad.sum()

for a in [900, 925, 1200]:
    row = []
    for kind in kinds:
        value, g = constant_score(rents, a, kind, 200)
        row.append((round(float(value), 2), round(float(g), 3)))
    print(a, row)
```

Each pair shows the loss followed by the chosen derivative. The columns are MSE, MAE, Huber.

```text
900 [(515000.0, -600.0), (360.0, 0.0), (61500.0, -20.0)]
925 [(500625.0, -550.0), (365.0, 0.2), (61250.0, 0.0)]
1200 [(425000.0, 0.0), (520.0, 0.6), (84000.0, 120.0)]
```

At 900, $S(900)=100$, so the Huber derivative is $-100/5=-20$. At 925 three labels are below and two above. Thus the MAE derivative is $(3-2)/5=0.2$. At 1,200 the mean residual is zero, so the MSE derivative vanishes.

**Check the kitchen calculations on a different table.** Use a separate prediction for every row. The comparison function `assert_allclose` raises an error if numerical results differ beyond its rounding tolerance.

```python
times = [8, 12, 16, 25]
estimates = [10, 12, 15, 20]
actual = [score_grad(times, estimates, k, 2)[0] for k in kinds]
np.testing.assert_allclose(actual, [7.5, 2.0, 2.625])
_, gh = score_grad(times, estimates, "huber", 2)
np.testing.assert_allclose(gh, [0.5, 0, -0.25, -0.5])
np.testing.assert_allclose(gh.sum(), -0.25)
```

The last test checks the derivative for one delay shared by all orders.

<!-- page -->

### 7.3 NumPy · Solve for the best constant quote

We can compute the mean by addition and division. For MAE, sort the array and choose the midpoint of the two middle positions. For odd length they coincide. For Huber use Section 5.7. The function accepts one positive scalar threshold and a tolerance in the same units as the labels.

```python
def fit_quote(y, kind, delta=1.0, tol=1e-9):
    y = vector(y)
    n = y.size
    if kind == "mse":
        return float(y.sum() / n)
    if kind == "mae":
        ordered = np.sort(y)
        left = ordered[(n - 1) // 2]
        right = ordered[n // 2]
        return float(0.5*left + 0.5*right)
    if kind != "huber":
        raise ValueError("Unknown loss")
    check_delta(delta)
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("Invalid tolerance")

    lo, hi = float(y.min()), float(y.max())
    for _ in range(200):
        mid = 0.5*lo + 0.5*hi
        if (hi - lo) / 2 <= tol:
            return mid
        if mid == lo or mid == hi:
            raise ArithmeticError("Tolerance below precision")
        pull = np.clip(y - mid, -delta, delta).sum()
        if pull == 0:
            return mid
        if pull > 0:
            lo = mid
        else:
            hi = mid
    raise ArithmeticError("Bisection budget exhausted")

quotes = [fit_quote(rents, k, 200) for k in kinds]
np.testing.assert_allclose(quotes, [1200, 900, 925],
                           atol=1e-8, rtol=0)
print([round(a, 2) for a in quotes])
```

The result is `[1200.0, 900.0, 925.0]`. The operator `//` performs floor division, rounding a positive quotient down to an integer. Python indexes from zero. For five entries, the indices `(5-1)//2` and `5//2` both give 2. For four they give 1 and 2.

The search can return early if the sum is exactly zero or the interval is narrow enough. With one label or identical labels the starting width is already zero. The iteration limit is a guard against unproductive searches on extreme numerical inputs.

<!-- page -->

### 7.4 NumPy · Test the branches and the search

The revised rent example has four inner rows and one outer row at the solution. A solver could accidentally be tailored to that arrangement. Try several different cases, including a flat interval, an even-length table, identical labels and every fifth rent in Figure 6.3 at one-dollar intervals.

```python
assert fit_quote([1, 1, 4], "mae") == 1
assert fit_quote([8, 12, 16, 30], "mae") == 14
assert fit_quote([5, 5, 5], "huber", 2) == 5
bus = fit_quote([10, 22], "huber", 4)
assert 14 <= bus <= 18
np.testing.assert_allclose(
    constant_score([10, 22], bus, "huber", 4), [16, 0])

for r in range(1000, 2501):
    y = [800, 850, 900, 950, r]
    expected = min((3500 + r)/5, 925)
    got = fit_quote(y, "huber", 200)
    assert abs(got - expected) < 1e-8

cents = fit_quote(100*rents, "huber", 20000)
assert abs(cents / 100 - quotes[2]) < 1e-8
```

Here `1e-8` means $10^{-8}$, one hundred-millionth. The tests use an absolute tolerance for comparisons involving division. The bus check accepts any minimizer and verifies the loss and derivative separately.

### Check the sign using two nearby scores

The **central difference** approximates a derivative by evaluating the loss a distance $h$ to each side of a point and dividing the difference by the separation $2h$.

```python
a, h = 937.0, 0.001
for kind in kinds:
    _, g = constant_score(rents, a, kind, 200)
    plus, _ = constant_score(rents, a+h, kind, 200)
    minus, _ = constant_score(rents, a-h, kind, 200)
    numerical = (plus - minus) / (2*h)
    np.testing.assert_allclose(numerical, g, atol=1e-6, rtol=0)
```

The quote of 937 avoids every MAE corner. At $e=0$ the central difference of $|e|$ gives $(|h|-|-h|)/(2h)=0$. That result alone cannot certify differentiability. The two one-sided slopes from Section 2.3 still disagree.

<!-- page -->

### 7.5 NumPy · Change the loss in Chapter 5’s loop

For a line, the first derivative is the sum of the individual prediction derivatives. The second is their dot product with $z$, meaning multiply matching values and add. In NumPy the operator `@` computes this dot product for one-dimensional vectors. We will use the same function in the mini project.

```python
def line_grad(p, z, y, kind, delta=1.0):
    a, c = vector(p)
    z = vector(z)
    value, d = score_grad(y, a + c*z, kind, delta)
    return value, np.array([d.sum(), z @ d])

def train_line(start, z, y, kind, delta, rate, steps):
    if not np.isfinite(rate) or rate <= 0 or steps < 0:
        raise ValueError("Check rate and step count")
    p = vector(start).copy()
    line_grad(p, z, y, kind, delta)  # Validate even for zero steps.
    for _ in range(steps):
        _, g = line_grad(p, z, y, kind, delta)
        p -= rate*g
        if not np.isfinite(p).all():
            raise FloatingPointError("Nonfinite parameters")
    return p

wide_z = [-1, 0, 1, 10]
wide_y = [780, 900, 1020, 2600]
p0 = [900, 120]
_, g = line_grad(p0, wide_z, wide_y, "huber", 100)
p1 = train_line(p0, wide_z, wide_y, "huber", 100, 0.1, 1)
np.testing.assert_allclose(g, [-25, -250])
np.testing.assert_allclose(p1, [902.5, 145])
print(g.tolist(), p1.tolist())
```

Expected output

```text
[-25.0, -250.0] [902.5, 145.0]
```

The loop makes a copy so that updates cannot modify the caller’s starting values. `p -= rate*g` applies both changes using the same old predictions. We have reused the entire training structure from Chapter 5. Only the rule for producing `d` changes when we change the loss.

**Before comparing runs.** Determine which metric the task requires. Give each training objective a suitable learning rate and check that its optimization has made enough progress. For a single quote we can skip the rate question by using `fit_quote`. For a line, check gradients or derive a reference solution when possible. A poor update schedule can make an otherwise suitable loss look ineffective.

<!-- page -->

### 7.6 PyTorch from scratch · Build the scalar objectives

A **tensor** is an array of numbers that PyTorch can track through calculations. **Automatic differentiation** computes derivatives through the recorded operations. We will first build each loss ourselves and then compare its values and derivatives with PyTorch’s built-in routines.

Use one-dimensional floating-point tensors of the same shape. The code below uses 64-bit values on the CPU. The functions `square`, `abs` and `clamp` act on individual entries. The last operation limits the size used in the quadratic part of Huber.

```python
import torch

dtype = torch.float64

def objective(pred, target, kind, delta=1.0):
    if pred.ndim != 1 or pred.shape != target.shape:
        raise ValueError("Expected two aligned vectors")
    if not pred.numel() or not torch.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    if not torch.isfinite(target).all():
        raise ValueError("Invalid labels")
    e = target - pred
    if kind == "mse":
        return e.square().mean()
    if kind == "mae":
        return e.abs().mean()
    if kind != "huber":
        raise ValueError("Unknown loss")
    check_delta(delta)
    t = e.abs()
    r = t.clamp(max=delta)
    return (0.5*r.square() + delta*(t-r)).mean()

trents = torch.tensor(rents, dtype=dtype)
for kind in kinds:
    a = torch.tensor(900., dtype=dtype, requires_grad=True)
    value = objective(a.expand_as(trents), trents, kind, 200)
    value.backward()
    print(kind, value.item(), a.grad.item())
```

Expected output

```text
mse 515000.0 -600.0
mae 360.0 0.0
huber 61500.0 -20.0
```

`requires_grad=True` marks the shared quote for differentiation. `expand_as` presents it once per label. `backward()` traces the operations back to that single number and **sums** the contributions from all its uses. `.item()` extracts a Python number. A new quote is created each time, so no old gradient can accumulate.

<!-- page -->

### 7.7 PyTorch · Compare values and derivatives row by row

Use PyTorch’s functional interface, which provides ready-to-call losses. `l1_loss` is the library name for absolute error with a mean by default. The argument `reduction="mean"` asks the library to average all row penalties. `torch.autograd.grad` returns a derivative tensor directly. It avoids adding anything to the input’s `.grad` field.

Construct a test with residuals below, at and above the two Huber joins. Include zero to test the MAE convention.

```python
import torch.nn.functional as F

target = torch.tensor([-5., -2., -1., 0., 1., 2., 5.],
                      dtype=dtype)
pred = torch.zeros_like(target, requires_grad=True)
builtins = {
    "mse": F.mse_loss,
    "mae": F.l1_loss,
    "huber": lambda p, y: F.huber_loss(p, y, delta=2.0,
                                      reduction="mean")
}

for kind in kinds:
    ours = objective(pred, target, kind, 2.0)
    theirs = builtins[kind](pred, target)
    g1, = torch.autograd.grad(ours, pred)
    g2, = torch.autograd.grad(theirs, pred)
    expected, g3 = score_grad(target.numpy(), np.zeros(7),
                              kind, 2.0)
    torch.testing.assert_close(ours, theirs)
    torch.testing.assert_close(g1, g2)
    np.testing.assert_allclose(ours.item(), expected)
    np.testing.assert_allclose(g1.numpy(), g3, atol=1e-12)
    print(kind, round(ours.item(), 6))
```

Expected output

```text
mse 8.571429
mae 2.285714
huber 3.0
```

The one-element tuple returned for a single input is unpacked by `g1, = ...`. The two loss calculations each have their own record of operations. At the threshold the inner and outer first derivatives agree. At zero the absolute loss uses PyTorch’s choice of a zero derivative value for its backward calculation.

For a manual check, the sum of the seven Huber penalties is $2(8+2+0.5)+0=21$. Dividing by seven gives 3. A match on the mean alone could hide swapped rows. The gradient check also tests every sign and the factor of one seventh.

<!-- page -->

### 7.8 PyTorch · Huber and smooth L1 use different scales

PyTorch’s `smooth_l1_loss` takes a positive transition parameter called `beta`, written $\beta$. Its formula for $\beta>0$ divides the quadratic part by $\beta$ and uses slope 1 in the positive outer region. Denote one penalty by $Q_\beta(e)$.

$$
Q_\beta(e)=
\begin{cases}
e^2/(2\beta) & |e|\leq\beta,\\
|e|-\beta/2 & |e|>\beta.
\end{cases}
$$

With $\delta=\beta$, multiplying the first branch by $\beta$ gives $e^2/2$. Multiplying the second by $\beta$ gives $\beta(|e|-\beta/2)$. Therefore $H_\beta(e)=\beta Q_\beta(e)$ in both regions. The equality also holds for the means and their gradients. This is why threshold 1 in the Fast R-CNN example makes both conventions agree exactly.

```python
for beta in [0.5, 1.0, 2.0, 10.0]:
    h = F.huber_loss(pred, target, delta=beta)
    smooth = F.smooth_l1_loss(pred, target, beta=beta)
    dh, = torch.autograd.grad(h, pred)
    ds, = torch.autograd.grad(smooth, pred)
    torch.testing.assert_close(h, beta * smooth)
    torch.testing.assert_close(dh, beta * ds)
    print(beta, round(h.item(), 4), round(smooth.item(), 4))
```

The three columns are the threshold, Huber loss and smooth L1 loss.

```text
0.5 1.0357 2.0714
1.0 1.8571 1.8571
2.0 3.0 1.5
10.0 4.2857 0.4286
```

With threshold 10 all seven residuals are in the quadratic region. The Huber mean is $60/(2\times7)=30/7\approx4.2857$, exactly half the MSE. For threshold 2, Huber’s derivative is twice the smooth L1 derivative. To produce the same plain gradient descent step, use twice the Huber learning rate when switching to smooth L1 at that threshold.

**A tuning trap.** The first column changes the very definition of the loss. Choosing the threshold by asking which row has the smallest raw Huber number would reward shrinking its scale. Compare candidate predictions with a fixed validation metric.

<!-- page -->

### 7.9 PyTorch · Reproduce the median puzzle

At the median of $[1,1,4]$, the MAE function has a corner. Ask PyTorch for its chosen gradient, move once, then measure the loss again. A learning rate of 0.3 makes the change visible.

```python
tied = torch.tensor([1., 1., 4.], dtype=dtype)
a = torch.tensor(1., dtype=dtype, requires_grad=True)
before = F.l1_loss(a.expand_as(tied), tied)
before.backward()
with torch.no_grad():
    a -= 0.3 * a.grad
    after = F.l1_loss(a.expand_as(tied), tied)
print(round(a.grad.item(), 6), round(a.item(), 2))
print(before.item(), round(after.item(), 6))
assert after > before
```

Expected output

```text
-0.333333 1.1
1.0 1.033333
```

Each tie contributed zero and the remaining example contributed $-1/3$ after averaging. The new quote is $1-0.3(-1/3)=1.1$. Its absolute errors are $0.1,0.1,2.9$. Their mean is $3.1/3\approx1.033333$, exactly as predicted in Section 5.4. The block uses `no_grad` to keep the parameter update outside the recorded differentiation steps.

### A second median convention

On an even-length vector, `torch.median` returns the lower middle value, while `np.median` returns the midpoint of the two middle values. Compare them on the buses.

```python
durations = torch.tensor([10., 22.], dtype=dtype)
low = torch.median(durations).item()
middle = np.median(durations.numpy())
for a in [low, middle, 22.0]:
    value, _ = constant_score([10, 22], a, "mae")
    print(float(a), value)
    assert value == 6
```

All three values, 10, 16 and 22, give a mean absolute miss of 6. Any selection among equally good training solutions may produce different predictions in use. Record which convention you adopt. For our constant model we take the midpoint.

<!-- page -->

### 7.10 PyTorch · Train a line using the same interface

To compare the two frameworks, use the same starting pair, same rows and rate, and the same number of full-batch updates. The line below is built from its two coefficients. PyTorch calculates the gradient for them through the loss defined in Section 7.6.

```python
def train_torch(start, z, y, kind, delta, rate, steps):
    if not np.isfinite(rate) or rate <= 0 or steps < 0:
        raise ValueError("Check rate and step count")
    z = torch.tensor(vector(z), dtype=dtype)
    y = torch.tensor(vector(y), dtype=dtype)
    p = torch.tensor(vector(start), dtype=dtype, requires_grad=True)
    if p.numel() != 2 or z.shape != y.shape:
        raise ValueError("Check parameter and data shapes")
    with torch.no_grad():
        objective(p[0] + p[1]*z, y, kind, delta)
    for _ in range(steps):
        p.grad = None
        pred = p[0] + p[1]*z
        loss = objective(pred, y, kind, delta)
        loss.backward()
        with torch.no_grad():
            p -= rate * p.grad
            if not torch.isfinite(p).all():
                raise FloatingPointError("Nonfinite parameters")
    return p.detach().numpy()

for kind in kinds:
    args = (p0, wide_z, wide_y, kind, 100, 0.1, 1)
    reference = train_line(*args)
    result = train_torch(*args)
    np.testing.assert_allclose(result, reference)
    print(kind, result.tolist())
```

Expected output

```text
mse [925.0, 370.0]
mae [900.025, 120.25]
huber [902.5, 145.0]
```

`p.grad = None` clears the previous gradient. `detach()` returns a tensor separated from the differentiation record. `*args` passes the entries of a tuple as separate function arguments. The code uses CPU tensors so we can inspect them directly as NumPy arrays.

The three exact predictions on the first three rows initially contribute zero. At $z=10$, the MSE pull of $2(500)=1000$ produces a slope step of $0.1(10)(1000)/4=250$. The MAE pull of 1 produces $0.25$. The Huber pull of 100 produces 25. This one-step comparison isolates the loss choice. It does not establish which trained model will predict best.

<!-- page -->

## 8. Common mistakes

### Choosing the wrong question

**Calling the mean the typical case.** A few long trips can put the mean above the time most people experience. Decide whether you want the expected total, a small average absolute miss, protection against large misses or a one-sided guarantee. Translate that decision into a reporting rule.

**Calling a high observation a mistake.** The revised lease might be a data-entry error or a furnished apartment with services. Check how it was recorded and what the model is supposed to cover. A correction to documented bad data and a decision to limit the influence of real expensive apartments have different consequences.

**Comparing unlike scores.** A Huber score of 3 and an MAE of 4 do not rank two models. Apply the same metric to both sets of predictions on the same examples. Even two Huber scores with different thresholds use different rules.

### Getting the calculus almost right

**Dropping the sign change.** With $e=y-\hat y$, the Huber derivative with respect to a prediction is the negative clipped residual. Test a single underprediction. The next small descent step should raise that prediction if it is the only parameter.

**Treating every corner like a stationary point.** A stationary point of a differentiable function has zero derivative. At an MAE corner the derivative does not exist. Check both one-sided slopes or the median counts. A library’s selected zero for a single tied row tells you only what that row supplied to the backward calculation.

**Clipping the loss value.** Replacing a large cost by a fixed maximum makes its slope zero beyond that maximum. Huber keeps charging for every extra unit. Also, clipping a sum of derivatives after combining rows gives a different result from clipping each residual before combining it with other rows.

### Misreading the implementation

**Switching away from half MSE without changing the rate.** Chapter 5’s derivatives double under ordinary MSE. Halve the learning rate to reproduce a plain gradient step. For Huber and smooth L1, check the threshold and the scaling convention.

**Keeping a numerical threshold when changing units.** A threshold of 200 cents means two dollars. If you divide rents by a scale before training, divide the threshold by the same scale. Convert predictions and reporting metrics back into meaningful units.

**Losing a rare but important subgroup.** A small average error can conceal a large miss on a particular type of home. Keep the rare cases in the evaluation, report their individual errors when the set is small and seek more data before claiming a pattern.

<!-- page -->

## 9. Ten exercises

Use residual $e=y-\hat y$, full MSE and the Huber convention of Section 4. Give units where the question supplies them. Work through the arithmetic before reading the [full solutions](#solutions-to-the-ten-exercises) after the mini project.

### Easy · Read the penalty and its slope

**1. Three delivery times.** Actual delivery times are $[10,14,23]$ minutes. The estimates are $[12,14,17]$. Compute all residuals, MSE, RMSE, MAE and mean Huber loss at threshold 3. Which order accounts for the largest share of squared error? What is its share?

**2. A change of one dollar.** At threshold 4, tabulate the squared, absolute and Huber penalties and their pulls for residuals $-6,-4,0,2,4,6$. Use the zero choice at the MAE corner. A quote has residual 6. By how much does its Huber penalty fall when the quote increases by one? Repeat at residual 2. Compare the finite changes with the starting pulls.

**3. A small even sample.** A device takes readings $[2,4,8,30]$. Find the unique best constant under MSE and the whole set of best constants under MAE. Compute the MAE at its midpoint and at the mean. Explain why altering 30 to 300 changes one answer much more than the other.

### Medium · Solve and debug

**4. A weighted forecast.** A repair takes 10 minutes with probability 0.6 and 50 minutes with probability 0.4. Work out the predictions minimizing expected MSE, MAE and Huber loss with threshold 6. Verify that each Huber branch you used applies. Compute the expected absolute miss at all three predictions.

**5. Watch the flat interval disappear.** Two readings are 0 and 20. Treat the Huber threshold $\delta$ as a variable. Find all optimal quotes for $0<\delta<10$, $\delta=10$ and $\delta>10$. Prove that there are no additional minimizers. Name a case in which bisection could return the same answer as MSE even though the Huber minimum is flat.

**6. Dollars, cents and a forgotten conversion.** Use the five revised leases in Section 1. Convert all labels to cents but accidentally leave the Huber threshold at 200. Find a minimizing quote in dollars under this mistaken setting. Then correct the threshold and recompute the quote. How do the mean Huber penalty and the prediction derivative scale under the correct conversion?

<!-- page -->

### Medium continued · Compare two reported scores

**7. Why is RMSE at least MAE?** Put $t_i=|e_i|$ and $\bar t=(1/n)\sum_i t_i$. Expand $(1/n)\sum_i(t_i-\bar t)^2$ and express the result using MSE and MAE. Prove $\mathrm{RMSE}\geq\mathrm{MAE}$ and give the exact condition for equality. Construct two sets of four residuals with equal MAE but different RMSE.

### Hard · Extend the reasoning

**8. How many extreme labels can bend the quote?** A table contains $m$ zeros and $k$ identical high labels $D$, where $m,k$ are positive integers and $D>2\delta>0$. Fit a single constant using Huber loss.

- Find the complete minimizing set when $m>k$, $m=k$ and $m<k$.
- For fixed $m,k,\delta$, identify which answers stay bounded as $D$ grows.
- Compare with the MSE and MAE predictions. Explain what the exercise says about treating many high rents as a few unusual cases.

**9. A more costly underestimate.** A depot pays three dollars for each unit of demand left unfilled and one dollar for each unused unit of stock. Its forecast $a$ is also the amount it stocks. A single day with demand $y$ costs

$$
C(y,a)=
\begin{cases}
3(y-a) & y>a,\\
a-y & y\leq a.
\end{cases}
$$

Using counts below, tied and above the stock level, derive the left and right slopes of the average cost. What fraction of observations must lie at or below an optimal $a$? What fraction must lie at or above it? Find the optimal level for five equally likely demands $[2,3,4,9,12]$. Compare its mean cost with stocking the median.

**10. Can a loss change the whole line?** Fit $\hat y=a+cz$ to inputs $[-1,0,1]$ and labels $[0,0,12]$. Use each of MSE, MAE and Huber loss with threshold 2.

1. For fixed $a$, show that $c=6$ minimizes the combined penalty of the two outer rows under all three rules. You may use the fact that a convex function lies below the segment joining any two points on its graph. Check whether other slopes can tie at the final optimum.
2. Solve for each best $a$, give all three predictions under each rule and verify the residual balance or the appropriate subgradient condition.
3. Explain what is special about the two input positions $-1$ and 1. Would the same tilt have to win for arbitrary inputs?

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**First decide the job.** A loss defines which errors matter during fitting. Compare the resulting predictions under one fixed metric on held-out examples. A prediction suited to estimating total rent can differ from one that minimizes the average absolute miss.

For a label $y$, prediction $\hat y$ and signed residual $e=y-\hat y$, compute the following row penalties. Average them over the $n$ examples.

| Loss | One-row cost | Pull $\psi(e)$ | Best common quote |
|:--|:--|:--|:--|
| MSE | $e^2$ | $2e$ | Mean |
| MAE | $\lvert e\rvert$ | $\operatorname{sign}(e)$ | Any median |
| Huber | $H_\delta(e)$ | $\operatorname{clip}(e,-\delta,\delta)$ | Zero total pull |

$$
H_\delta(e)=
\begin{cases}
e^2/2 & |e|\leq\delta,\\
\delta(|e|-\delta/2) & |e|>\delta.
\end{cases}
$$

**Why these centers?** A quote $a$ has MSE equal to the minimum plus $(a-\bar y)^2$. For MAE there can be at most half the rows strictly below and at most half strictly above a minimizing quote. For Huber, search between the extreme labels. Positive total pull calls for a higher quote, negative for a lower one.

**How a step changes.** With predictions $a+cz_i$ and residuals $e_i$, the two derivatives or chosen subgradients are

$$
g_a=-\frac1n\sum_i\psi(e_i),\qquad
g_c=-\frac1n\sum_i z_i\psi(e_i).
$$

Subtract the learning rate times each component. The minus signs come from defining residuals as actual minus predicted. At zero absolute error, any single-row slope from $-1$ to 1 is valid. A program’s choice may leave a nonzero total at a median.

**Scales.** MAE and RMSE share the label’s units. MSE and Huber use squared units. Convert $\delta$ with the labels. For the same positive threshold, PyTorch’s smooth L1 equals Huber divided by the threshold. A large input can still magnify a bounded residual pull.

> **One changed lease.** Replacing 1,000 by 2,500 among rents of 800, 850, 900, 950 and 1,000 moves the mean from 900 to 1,200. The median stays at 900. With threshold 200, Huber follows the rising mean until the fifth rent reaches 1,125, then holds the quote at 925.

<!-- page -->

### Mini project · Which rent errors should move the line?

**Time budget** · About 40 minutes using the Section 7 notebook. Every lease in this project is synthetic and belongs to a different apartment.

The office can now see floor area. It wants a straight line that performs well on **mean absolute error in dollars per month**. Four training rents appear to follow a consistent pattern. An unusually expensive lease lies right in the middle of the area range. A colleague proposes dropping it. You have checked the lease and found no recording error, so keep it and investigate how the choice of loss affects the fit.

| Role | Areas in square meters | Signed rents in dollars |
|:--|:--|:--|
| Training | 30, 40, 50, 60, 70 | 660, 780, 2,400, 1,020, 1,140 |
| Validation | 35, 45, 55, 65 | 715, 855, 985, 1,140 |
| Test | 32, 48, 58, 68 | Reveal on the scoring page |

Use $z=(x-50)/10$ and $\hat y=a+cz$. Train four candidate lines. In order, use MSE, MAE, Huber with $\delta=80$ and Huber with $\delta=200$. Choose by lowest validation MAE, breaking an exact tie in favor of the first candidate in this list. Preserve the chosen parameters and evaluate once on the test leases.

### Your deliverable

1. Use the first and last training apartments to find a reference line. Check it on all five apartments and record the residuals.
2. Fit **both** parameters for each objective. The symmetry of the area values will help. Verify that no alternative tilt could improve the answer.
3. Write the training loss under each rule and then compute the same validation metric for all four. Explain why the numbers in the training column cannot be used to choose a winner.
4. Confirm the smooth fits with the NumPy and PyTorch training loops. For the MAE fit, supply a subgradient proving optimality even if the library’s chosen derivative is nonzero.
5. Save one line, write its four test quotes, then reveal the test rents. Report MAE, RMSE, the worst miss and its share of total absolute error. Write a short recommendation.

**Hint.** For the two apartments equally far from the reference area, a change in tilt adds a quantity to one residual and subtracts that same quantity from the other. What happens to the average of those two residuals?

Stop here to attempt the project. The next pages show the full calculation.

<!-- page -->

### Mini project · Solve for the tilt first

The endpoint features are $-2$ and $2$. A line through those two rents has slope and center

$$
c=\frac{1140-660}{2-(-2)}=\frac{480}{4}=120,\qquad
a=660-120(-2)=900.
$$

The reference predictions are $660,780,900,1020,1140$. Subtract them from the labels. The residuals are $0,0,1500,0,0$. This calculation gives us a convenient place to measure changes. The unusual row remains in the fit.

Let $u=a-900$ be a shift in height and $v=c-120$ a shift in tilt. At $z_i$ the prediction changes by $u+vz_i$, so the new residuals are

$$
-u+2v,\quad -u+v,\quad 1500-u,\quad -u-v,\quad -u-2v.
$$

### A symmetry argument for all four candidates

For any convex penalty $\ell$, the value at the midpoint of two inputs cannot exceed the average of the two endpoint values. This follows directly from the straight-segment definition of convexity in Section 5.4. The penalties here have that property. To see it from Section 5.8, put $s$ at the midpoint of two residuals $s+d$ and $s-d$, where $d$ is half their separation. The supporting inequalities give

$$
\begin{aligned}
\ell(s+d)&\geq\ell(s)+\psi(s)d,\\
\ell(s-d)&\geq\ell(s)-\psi(s)d,\\
\ell(s+d)+\ell(s-d)&\geq2\ell(s).
\end{aligned}
$$

Take $s=-u$. Apply the result once with $d=2v$ and once with $d=v$. The middle row has $z=0$, so changing $v$ does nothing to it. The sum of all five penalties is at least

$$
4\ell(-u)+\ell(1500-u).
$$

At $v=0$ both inequalities are equalities. Thus **for every possible height** we can minimize over tilts by choosing $c=120$. The remaining problem is one common shift $u$ fitted to labels $[0,0,1500,0,0]$.

This reduction depends on pairs of equal original residuals at opposite feature values. With the costly apartment at one end of the area range, changing the tilt would also change that large residual. The same reasoning would no longer apply.

<!-- page -->

### Mini project · Solve for the height

**MSE.** The mean shift is $(0+0+1500+0+0)/5=300$, giving $a=1200$. Four residuals are $-300$ and one is $1200$. The training MSE is

$$
[4(300^2)+1200^2]/5=(360000+1440000)/5=360000.
$$

**MAE.** The sorted shifts are $0,0,0,0,1500$. Their median is zero. This gives $a=900$ and MAE $1500/5=300$. At $u=0$, any departure $v$ from the proposed slope adds $2|v|+|v|+|v|+2|v|=6|v|$ to the total absolute loss. Only $v=0$ achieves the minimum.

**Huber.** Suppose the four identical residuals $-u$ are inside the threshold and $1500-u$ is above it. Then

$$
S(u)=4(-u)+\delta=0,\qquad 4u=\delta,\qquad u=\delta/4.
$$

For $\delta=80$ the shift is 20, and $1500-20=1480>80$. For $\delta=200$ the shift is 50, and $1500-50=1450>200$. The four smaller misses are strictly inside in both cases. The total pull decreases through zero, so the minimizing height is unique.

Compute the Huber means. The four ordinary rows use the quadratic formula and the exceptional row uses the outer one.

$$
\begin{aligned}
L_{80}&=[4(20^2/2)+80(1480-40)]/5\\
&=(800+115200)/5=23200,\\
L_{200}&=[4(50^2/2)+200(1450-100)]/5\\
&=(5000+270000)/5=55000.
\end{aligned}
$$

For MSE, a pair at residuals $s+d,s-d$ adds $2d^2$ beyond the cost at $s,s$. In the Huber fits the four regular residuals lie strictly in the quadratic region. For any sufficiently small nonzero tilt change, at least one pair therefore costs strictly more. A larger change cannot tie either. Two minimizing tilts for a convex function would force every tilt between them to be a minimum, contradicting the increase near zero.

**Check the MAE corner.** Give each zero residual a pull of $-1/4$ and the large positive residual a pull of 1. The sum is $4(-1/4)+1=0$. The products with $z$ also sum to zero by symmetry. Section 5.8 proves this is an optimal fit. A routine choosing zero at all ties would instead give the height component $-1/5$.

<!-- page -->

### Mini project · Check the fits in two frameworks

Reproduce the four derived fits numerically by applying the constant solver to the residuals of the reference line. Compute its slope from the two endpoint observations and its center from the first row. Next check the smooth objectives using 240 full-batch updates starting at a different line. The step count and rate are for this small scaled table.

```python
train_x = np.array([30., 40., 50., 60., 70.])
train_y = np.array([660., 780., 2400., 1020., 1140.])
z = (train_x - 50) / 10
c0 = (train_y[-1] - train_y[0]) / (z[-1] - z[0])
a0 = train_y[0] - c0*z[0]
offsets = train_y - (a0 + c0*z)
candidates = [("mse", 1), ("mae", 1),
              ("huber", 80), ("huber", 200)]
fits = []
losses = []
for kind, delta in candidates:
    u = fit_quote(offsets, kind, delta)
    p = np.array([a0 + u, c0])
    fits.append(p)
    value, grad = line_grad(p, z, train_y, kind, delta)
    losses.append(value)
    if kind != "mae":
        np.testing.assert_allclose(grad, 0, atol=1e-8)
        args = ([830, 80], z, train_y, kind, delta, 0.2, 240)
        for fit in (train_line, train_torch):
            np.testing.assert_allclose(fit(*args), p,
                                       rtol=0, atol=1e-8)

pull = np.array([-0.25, -0.25, 1., -0.25, -0.25])
np.testing.assert_allclose([pull.sum(), z @ pull], [0, 0])
np.testing.assert_allclose(losses, [360000, 300, 23200, 55000])
np.testing.assert_allclose(fits, [[1200, 120], [900, 120],
                                  [920, 120], [950, 120]])
```

The second item in each pair in `candidates` is a threshold. The MSE and MAE functions ignore it. For MAE we used the exact median solution and checked the zero subgradient pair directly. For the other fits the two loops independently learned the same line starting from $a=830,c=80$.

The reference-line reduction is justified by the preceding symmetry proof. It is not a general procedure for estimating a slope from only two training rows.

<!-- page -->

### Mini project · Compare on a common scale

The validation features are $-1.5,-0.5,0.5,1.5$. With $c=120$, these positions subtract 180 or 60 from the height or add 60 or 180. For instance, the Huber fit with threshold 80 predicts $920-180=740$ at 35 square meters.

| Fit | Training objective | Four validation quotes | Validation MAE |
|:--|--:|:--|--:|
| MSE | 360,000 | 1,020, 1,140, 1,260, 1,380 | 276.25 |
| MAE | 300 | 720, 840, 960, 1,080 | 26.25 |
| Huber 80 | 23,200 | 740, 860, 980, 1,100 | **18.75** |
| Huber 200 | 55,000 | 770, 890, 1,010, 1,130 | 31.25 |

For Huber 80 the absolute errors are $25,5,5,40$, so the mean is $(25+5+5+40)/4=75/4=18.75$. The other rows give $(305+285+275+240)/4=276.25$, $(5+15+25+60)/4=26.25$ and $(55+35+25+10)/4=31.25$. We choose the third row. The different training objectives in column two are useful for checking calculations only.

```python
valid_x = np.array([35., 45., 55., 65.])
valid_y = np.array([715., 855., 985., 1140.])
test_x = np.array([32., 48., 58., 68.])

def predict(p, x):
    return p[0] + p[1] * ((x - 50) / 10)

valid = [np.abs(valid_y - predict(p, valid_x)).mean()
         for p in fits]
np.testing.assert_allclose(valid, [276.25, 26.25, 18.75, 31.25])
winner = int(np.argmin(valid))
assert candidates[winner] == ("huber", 80)
frozen = fits[winner].copy()
locked = predict(frozen, test_x)
print(locked.round(2).tolist())
```

Expected output

```text
[704.0, 896.0, 1016.0, 1136.0]
```

`np.argmin` returns the index of the first smallest value. `copy()` keeps the selected coefficients independent of later changes to the candidate list. The test quotes are now fixed. The center of 920 and slope of 120 give $920+120(-1.8)=704$ for the first test apartment.

<!-- page -->

### Mini project · Open the test rents

The signed rents are 689, 866, 1,036 and 1,816 dollars. The last is much higher than the line predicted. Keep it in the calculation.

| Area | Locked quote | Rent | Residual | Absolute miss | Square |
|--:|--:|--:|--:|--:|--:|
| 32 | 704 | 689 | $-15$ | 15 | 225 |
| 48 | 896 | 866 | $-30$ | 30 | 900 |
| 58 | 1,016 | 1,036 | 20 | 20 | 400 |
| 68 | 1,136 | 1,816 | 680 | 680 | 462,400 |

The absolute misses sum to $15+30+20+680=745$. The squares sum to $225+900+400+462400=463925$. Therefore

$$
\begin{aligned}
\mathrm{MAE}&=745/4=186.25\ \text{dollars},\\
\mathrm{MSE}&=463925/4=115981.25\ \text{dollars squared},\\
\mathrm{RMSE}&=\sqrt{115981.25}\approx340.56\ \text{dollars}.
\end{aligned}
$$

The last apartment accounts for $680/745\approx0.9128$, or about 91.3 percent of all absolute error.

```python
test_y = np.array([689., 866., 1036., 1816.])
assert locked.shape == test_y.shape
err = test_y - locked
miss = np.abs(err)
test_mae = miss.mean()
test_rmse = np.sqrt((err**2).mean())
np.testing.assert_allclose(miss, [15, 30, 20, 680], atol=1e-8)
np.testing.assert_allclose([test_mae, test_rmse**2],
                           [186.25, 115981.25])
worst = int(np.argmax(miss))
share = miss[worst] / miss.sum()
print(int(test_x[worst]), round(float(100*share), 1))
```

The output `68 91.3` identifies the apartment by area and reports its percentage share. Looking at the individual errors lets us distinguish widespread poor predictions from a result dominated by one large miss.

> **Sample recommendation.** The line trained with Huber threshold 80 won our validation comparison. On four new leases it missed by 186.25 dollars per month on average. Three misses were at most 30 dollars and one was 680. Before relying on area alone, I would ask which leases include services or furnishings and collect more examples with those details. These four leases cannot establish which loss will work best across the city.

<!-- page -->

## Solutions to the ten exercises

### 1. Three delivery times

Subtract the estimates from the observed times. The residuals in minutes are $10-12=-2$, $14-14=0$ and $23-17=6$. Their squares are 4, 0 and 36. Their absolute values are 2, 0 and 6. Hence

$$
\begin{aligned}
\mathrm{MSE}&=(4+0+36)/3=40/3\approx13.33\ \text{minutes squared},\\
\mathrm{RMSE}&=\sqrt{40/3}\approx3.65\ \text{minutes},\\
\mathrm{MAE}&=(2+0+6)/3=8/3\approx2.67\ \text{minutes}.
\end{aligned}
$$

At threshold 3, the residuals of $-2$ and 0 fall inside the quadratic region. Their penalties are $4/2=2$ and 0. The third penalty is $3(6-3/2)=3(4.5)=13.5$. The Huber average is $(2+0+13.5)/3=15.5/3\approx5.17$ minutes squared. The third order contributes $36/40=0.9$, or 90 percent, of the squared error.

### 2. A change of one dollar

Use $e^2$, $|e|$ and $H_4(e)$ for the penalties. Outside the threshold, $H_4(e)=4(|e|-2)$. The pulls are $2e$, the chosen sign and $e$ limited to the interval $[-4,4]$.

| $e$ | Square | Absolute | Huber | Square pull | Absolute pull | Huber pull |
|--:|--:|--:|--:|--:|--:|--:|
| $-6$ | 36 | 6 | 16 | $-12$ | $-1$ | $-4$ |
| $-4$ | 16 | 4 | 8 | $-8$ | $-1$ | $-4$ |
| 0 | 0 | 0 | 0 | 0 | 0 chosen | 0 |
| 2 | 4 | 2 | 2 | 4 | 1 | 2 |
| 4 | 16 | 4 | 8 | 8 | 1 | 4 |
| 6 | 36 | 6 | 16 | 12 | 1 | 4 |

Increasing the quote by one reduces the residual by one. From 6 to 5, Huber cost drops from $4(6-2)=16$ to $4(5-2)=12$. The decrease of 4 equals the initial pull times the unit step because the slope stays constant.

From 2 to 1, cost drops from $2^2/2=2$ to $1^2/2=0.5$. The decrease is 1.5. The starting pull was 2, but the pull falls to 1 along the way. A derivative describes a local rate. A finite change can experience several rates.

<!-- page -->

### 3. A small even sample

The mean is $(2+4+8+30)/4=44/4=11$. It uniquely minimizes MSE. Any point from 4 to 8 has at most two readings strictly below and at most two strictly above it. Outside that interval, at least three are on the same side. Therefore the full set of MAE minimizers is $[4,8]$.

At the midpoint $(4+8)/2=6$,

$$
L_{\rm MAE}(6)=(4+2+2+24)/4=32/4=8.
$$

At the mean of 11,

$$
L_{\rm MAE}(11)=(9+7+3+19)/4=38/4=9.5.
$$

Replacing 30 by 300 adds 270 to the total and $270/4=67.5$ to the mean. The new mean is $11+67.5=78.5$. The middle readings stay at 4 and 8. The optimal MAE quotes therefore stay unchanged, but the minimized MAE rises to $(4+2+2+294)/4=302/4=75.5$. A stable prediction can have a sharply rising cost.

### 4. A weighted forecast

The mean duration is $0.6(10)+0.4(50)=6+20=26$ minutes. The median is 10 because it has probability 0.6 on its own. Any prediction higher than 10 has more than half the probability below it. Anything lower has all the probability above it.

Try a Huber solution within six minutes of 10 and more than six below 50. The near label has pull $10-a$ and the far label has pull 6. Balance the weighted pulls.

$$
\begin{aligned}
0&=0.6(10-a)+0.4(6)\\
&=6-0.6a+2.4=8.4-0.6a,\\
a&=8.4/0.6=14.
\end{aligned}
$$

The residuals are $10-14=-4$ and $50-14=36$. Indeed $|-4|<6$ and $36>6$. Check the expected absolute errors in minutes.

| Candidate | Prediction | Expected absolute error |
|:--|--:|:--|
| Mean | 26 | $0.6(16)+0.4(24)=9.6+9.6=19.2$ |
| Median | 10 | $0.6(0)+0.4(40)=16$ |
| Huber | 14 | $0.6(4)+0.4(36)=2.4+14.4=16.8$ |

The Huber forecast moves four minutes toward the long repair. If the long duration rose further while its probability stayed at 0.4, the Huber forecast would still be 14.

<!-- page -->

### 5. Watch the flat interval disappear

For labels 0 and 20 the total pull at quote $a$ is

$$
S(a)=\operatorname{clip}(-a,-\delta,\delta)
+\operatorname{clip}(20-a,-\delta,\delta).
$$

For $a<0$ both residuals are positive and for $a>20$ both are negative. Restrict attention to $[0,20]$. There the low label pulls down by $\min(a,\delta)$ and the high label pulls up by $\min(20-a,\delta)$. The notation $\min$ chooses the smaller number.

$$
S(a)=\min(20-a,\delta)-\min(a,\delta).
$$

**Case 1.** For $0<\delta<10$, both magnitudes equal $\delta$ exactly when $\delta\leq a\leq20-\delta$. Below the interval the downward magnitude is $a<\delta$ while the upward magnitude is $\delta$. Above it the reverse holds. The entire minimizing interval is $[\delta,20-\delta]$.

**Case 2.** At $\delta=10$, the endpoints meet at 10. For $a<10$ within the data range, the upward pull is 10 and the downward magnitude is $a$. For $a>10$ the downward magnitude is 10 and the upward pull is $20-a$. Thus the total pull is zero only at 10.

**Case 3.** If $\delta>10$, at $a=10$ both residuals are in the quadratic region and cancel. For $0\leq a<10$ the downward magnitude is $a<10$. Both $20-a$ and $\delta$ exceed 10, so their minimum is larger than 10. The total pull is positive. For $10<a\leq20$ the downward magnitude exceeds 10 and the upward pull is below 10. Again the only minimizer is 10.

With $\delta=4$, the interval is $[4,16]$. Bisection starts at the midpoint of 0 and 20 and returns 10 immediately. It agrees with the MSE minimizer, although an entire interval also solves the Huber problem.

> **How to recognize a flat Huber fit.** Look for an interval in which all residuals are beyond the threshold, with equal numbers above and below. The pulls then cancel regardless of the exact quote in that interval.

<!-- page -->

### 6. Dollars, cents and a forgotten conversion

Keeping the threshold at 200 cents gives $\delta=200/100=2$ dollars. Work in dollars so we can read the size of the mistake. At $a=900$ the residuals are $-100,-50,0,50,1600$. Clipping to $[-2,2]$ gives

$$
-2-2+0+2+2=0.
$$

The mistuned fit returns 900 dollars, or 90,000 cents. The middle residual changes with the quote near this point, so the pull crosses zero and the answer is unique.

The correct threshold is $100(200)=20000$ cents. At a quote of 92,500 cents, the residuals in cents are

$$
-12500,\quad -7500,\quad -2500,\quad 2500,\quad 157500.
$$

After clipping, the total is $-12500-7500-2500+2500+20000=0$. The correctly converted quote is $92500/100=925$ dollars.

**How does the score scale?** Section 5.11 shows that each penalty is multiplied by $100^2=10000$. Since the row count is unchanged, so is the factor for the mean. The best Huber score of 61,250 squared dollars becomes $61250(10000)=612500000$ squared cents.

**How does its derivative scale?** Start with the individual prediction derivative before dividing by the row count. Let $e$ and $\delta$ denote dollar values. In cents it is

$$
-\operatorname{clip}(100e,-100\delta,100\delta)
=-100\operatorname{clip}(e,-\delta,\delta).
$$

To check this equality, if $e>\delta$ the two sides are both $-100\delta$. If $e<-\delta$ both are $100\delta$. Inside the interval both equal $-100e$. Dividing by $n$ or summing for a shared quote preserves this factor of 100.

The derivative is taken with respect to the **numerical quote in its own units**. Cost in squared cents grows by a factor of 10,000, while a step of one cent is only one hundredth of a dollar. The resulting rate of change grows by a factor of 100.

**A concrete check away from the minimum.** The shared derivative at a quote of 900 dollars with the intended threshold was $-20$. At 90,000 cents and threshold 20,000 cents, the clipped residuals sum to 10,000 cents. Dividing by five and reversing the sign gives $-2000$, exactly 100 times as large.

<!-- page -->

### 7. Why is RMSE at least MAE?

The nonnegative numbers $t_i=|e_i|$ have mean $\bar t=\mathrm{MAE}$. Their squares satisfy $t_i^2=e_i^2$. Expand the mean squared distance of the $t_i$ from their own mean.

$$
\begin{aligned}
\frac1n\sum_i(t_i-\bar t)^2
&=\frac1n\sum_i(t_i^2-2t_i\bar t+\bar t^2)\\
&=\frac1n\sum_i t_i^2-\frac{2\bar t}{n}\sum_i t_i
   +\frac{n\bar t^2}{n}\\
&=\mathrm{MSE}-\frac{2\bar t}{n}(n\bar t)+\bar t^2\\
&=\mathrm{MSE}-2\bar t^2+\bar t^2\\
&=\mathrm{MSE}-\mathrm{MAE}^2.
\end{aligned}
$$

Every square on the left is nonnegative, so $\mathrm{MSE}\geq\mathrm{MAE}^2$. Taking the nonnegative square root preserves the inequality. Since MAE is nonnegative, $\sqrt{\mathrm{MAE}^2}=\mathrm{MAE}$ and therefore

$$
\mathrm{RMSE}\geq\mathrm{MAE}.
$$

Equality holds exactly when every squared deviation is zero. That requires $t_i=\bar t$ for every row. The signs may vary, as long as all misses have the same magnitude.

**Two models with the same MAE.** Compare residuals $[-2,2,-2,2]$ and $[0,0,0,8]$.

| Quantity | First model | Second model |
|:--|:--|:--|
| MAE | $(2+2+2+2)/4=2$ | $(0+0+0+8)/4=2$ |
| MSE | $(4+4+4+4)/4=4$ | $64/4=16$ |
| RMSE | $\sqrt4=2$ | $\sqrt{16}=4$ |

The first model has identical error magnitudes. The second concentrates its error in a single example. Its mean squared distance of the absolute misses from 2 is

$$
\frac{(0-2)^2+(0-2)^2+(0-2)^2+(8-2)^2}{4}
=\frac{4+4+4+36}{4}=12.
$$

This agrees with $\mathrm{MSE}-\mathrm{MAE}^2=16-4=12$. The gap between those two squared quantities measures how unevenly the absolute misses are distributed.

<!-- page -->

### 8. How many extreme labels can bend the quote?

Below zero every label pulls up. Above $D$ every label pulls down. All solutions therefore lie in $[0,D]$. There the zeros pull down with magnitude $\min(a,\delta)$ each. The $D$ labels pull up with magnitude $\min(D-a,\delta)$ each.

Because $D>2\delta$, the interval from $\delta$ to $D-\delta$ has positive length. Use it to divide the search into three regions.

$$
S(a)=
\begin{cases}
k\delta-ma & 0\leq a\leq\delta,\\
(k-m)\delta & \delta\leq a\leq D-\delta,\\
k(D-a)-m\delta & D-\delta\leq a\leq D.
\end{cases}
$$

The expressions agree at shared endpoints. For instance, in the first region $D-a\geq D-\delta>\delta$, so every high observation supplies its maximum pull. In the middle region both groups are at their limits. In the last region the zeros are at their limit and each high observation contributes $D-a$.

**More zeros than high values.** If $m>k$, the middle pull is negative. The pull starts positive at zero, so the only root is in the first region. Solve it.

$$
k\delta-ma=0,\qquad ma=k\delta,\qquad a=\frac{k}{m}\delta.
$$

This lies strictly below $\delta$ because $k/m<1$. The answer is independent of $D$ while the separation condition holds.

**Equal counts.** If $m=k$, the middle pull is zero everywhere. To the left it equals $m(\delta-a)>0$ for $a<\delta$. To the right it equals $m(D-a-\delta)<0$ for $a>D-\delta$. The full minimizing set is $[\delta,D-\delta]$.

**More high values than zeros.** If $m<k$, the middle pull is positive. The root is in the last region.

$$
\begin{aligned}
k(D-a)-m\delta&=0,\\
D-a&=(m/k)\delta,\\
a&=D-(m/k)\delta.
\end{aligned}
$$

Since $m/k<1$, this lies strictly above $D-\delta$ and moves with $D$. The first and last regions have strictly decreasing pull. Together with the middle interval this accounts for every possible root.

<!-- page -->

### 8 continued · Compare the three rules

MSE chooses the mean $[m(0)+kD]/(m+k)=kD/(m+k)$. For any positive $k$ and fixed counts, that quantity grows without bound as $D$ increases. MAE chooses the median. When zeros are a majority the median is zero, when high labels are a majority it is $D$, and an even split leaves the entire interval from 0 to $D$.

| Counts | MSE | MAE | Huber |
|:--|:--|:--|:--|
| $m>k$ | $kD/(m+k)$ | 0 | $k\delta/m$ |
| $m=k$ | $D/2$ | $[0,D]$ | $[\delta,D-\delta]$ |
| $m<k$ | $kD/(m+k)$ | $D$ | $D-m\delta/k$ |

For the tie case there is no single answer to the boundedness question without a rule for choosing among minimizers. The lower Huber endpoint stays at $\delta$. The upper endpoint grows as $D-\delta$. The midpoint grows as

$$
\frac{\delta+(D-\delta)}{2}=\frac{D}{2}.
$$

Bisection starting at the two extreme labels would encounter that midpoint first. The median midpoint convention would also select $D/2$.

**A numerical check.** Let $D=1000$ and $\delta=20$. Compare a table with nine zeros and one high label with a second table where the counts are reversed.

- With nine zeros and one high label, MSE chooses $1000/10=100$, MAE chooses zero and Huber chooses $20/9\approx2.22$.
- With one zero and nine high labels, MSE chooses $9000/10=900$, MAE chooses 1,000 and Huber chooses $1000-20/9\approx997.78$.

The Huber cap applies to each row. Nine high labels can supply nine times the maximum pull of one low label. The same principle works in reverse. A rule intended to resist one exceptional observation does not tell us whether an entire group of expensive leases should be modeled separately.

> **What the toy example establishes.** For this repeated-value, single-quote problem, a strict majority of ordinary labels keeps the Huber answer bounded as the other labels move out. The line in Example 5 also had a feature multiplier. We cannot transfer this calculation to arbitrary inputs by counting rows alone.

<!-- page -->

### 9. A more costly underestimate

Let $n$ be the number of demands and $B,T,A$ the counts below, tied with and above a proposed stock level $a$. For a day below $a$, the cost is $a-y$ and its slope in $a$ is $+1$. For a day above $a$, the cost is $3(y-a)$ and the slope is $-3$. At a tie, moving from the left sees slope $-3$ and moving to the right sees slope $+1$.

Write $\bar C$ for the average cost. Add each set of slopes and divide by $n$.

$$
\begin{aligned}
\bar C'_-(a)
&=\frac{B-3T-3A}{n}
=\frac{B-3(n-B)}{n}=\frac{4B-3n}{n},\\
\bar C'_+(a)
&=\frac{B+T-3A}{n}
=\frac{(n-A)-3A}{n}=\frac{n-4A}{n}.
\end{aligned}
$$

Each slope increases when we cross a label. The same minimum test as in Section 5.3 therefore works.

$$
\begin{aligned}
4B-3n\leq0&\ \Longrightarrow\ B\leq3n/4
\ \Longrightarrow\ n-B\geq n/4,\\
n-4A\geq0&\ \Longrightarrow\ A\leq n/4
\ \Longrightarrow\ n-A\geq3n/4.
\end{aligned}
$$

At least three quarters must be at or below the stock level and at least one quarter at or above it. A **quantile** at fraction $q$ has at least fraction $q$ at or below it and at least $1-q$ at or above it. This is a 0.75 quantile.

For $[2,3,4,9,12]$, stocking 9 puts four of five at or below and two of five at or above. Below 9 there would be at most three of five at or below. Above 9 there would be at most one of five at or above. Thus 9 is the unique optimum.

| Stock | Costs for demands 2, 3, 4, 9, 12 | Mean cost |
|--:|:--|:--|
| 9 | $7,6,5,0,3(12-9)=9$ | $(7+6+5+0+9)/5=5.4$ |
| 4 | $2,1,0,3(9-4)=15,3(12-4)=24$ | $(2+1+0+15+24)/5=8.4$ |

Stocking the ordinary median of 4 costs three dollars more per day on average. Charging extra for a shortage has moved the target up in the sorted list.

<!-- page -->

### 10. Can a loss change the whole line?

The predictions are $a-c,a,a+c$. Subtract them from $0,0,12$ to get residuals $c-a,-a,12-a-c$. For fixed $a$, define $s=6-a$ and $v=c-6$. The outer residuals can be written as

$$
c-a=(6-a)+(c-6)=s+v,\qquad
12-a-c=(6-a)-(c-6)=s-v.
$$

Their average is $s$. By convexity $\ell(s+v)+\ell(s-v)\geq2\ell(s)$. Choosing $v=0$, hence $c=6$, attains this bound. The center residual $-a$ is independent of $c$. We can therefore solve for $a$ using the three adjusted labels $6,0,6$.

**MSE.** Their mean is $(6+0+6)/3=4$. At $a=4,c=6$ the predictions are $[-2,4,10]$ and residuals $[2,-4,2]$. The pulls $[4,-8,4]$ sum to zero, and their dot product with $[-1,0,1]$ is $-4+0+4=0$. MSE is $(4+16+4)/3=8$. No alternative slope ties because

$$
(s+v)^2+(s-v)^2=2s^2+2v^2
$$

exceeds $2s^2$ whenever $v\ne0$.

**MAE.** The sorted adjusted labels are $0,6,6$. Their median is 6. At $a=6,c=6$ the predictions are $[0,6,12]$ and the residuals $[0,-6,0]$. Choose residual subgradients $[1/2,-1,1/2]$. Both outer choices are allowed at zero. Their sum and their dot product with $z$ vanish. MAE is $(0+6+0)/3=2$. At this height $s=0$, so the outer cost is $|v|+|-v|=2|v|$. It vanishes only at $c=6$.

**Huber with threshold 2.** Try an $a$ between 4 and 6. The two outer residuals $6-a$ lie between 0 and 2 while the center has pull $-2$. For the sum to vanish,

$$
2(6-a)-2=0,\qquad 12-2a-2=0,\qquad 2a=10,\qquad a=5.
$$

The answer lies inside the assumed interval. The total pull $10-2a$ decreases strictly through zero here and cannot increase anywhere. Hence 5 is the only minimizing height. The predictions are $[-1,5,11]$ and residuals $[1,-5,1]$. The pulls are $[1,-2,1]$ with sum zero and dot product $-1+0+1=0$. The mean Huber penalty is $[0.5+2(5-1)+0.5]/3=3$.

<!-- page -->

### 10 continued · Does symmetry matter?

At the Huber solution $s=1$. For $0<|v|<1$, both $1+v$ and $1-v$ are strictly in the quadratic region. The combined outer cost is

$$
\frac{(1+v)^2+(1-v)^2}{2}
=\frac{1+2v+v^2+1-2v+v^2}{2}
=1+v^2.
$$

It exceeds the cost of 1 at $v=0$. A second minimizing slope farther away would force every slope between them to minimize by convexity. This contradicts the strict rise near zero. All three optimal lines therefore have the unique tilt 6, even though their heights differ.

**Change just the last input.** Now take $z=[-1,0,2]$ with the same labels $[0,0,12]$. The last residual is $12-a-2c$. The sum of the outer residuals becomes $c-a+12-a-2c=12-2a-c$, which depends on the tilt. The old symmetry is gone.

For MSE, zero total residual and zero feature-weighted residual require

$$
\begin{aligned}
0&=(c-a)-a+(12-a-2c)=12-3a-c,\\
0&=-(c-a)+2(12-a-2c)=24-a-5c.
\end{aligned}
$$

The first gives $a=(12-c)/3$. Multiply the second equation by 3 and substitute.

$$
0=72-(12-c)-15c=60-14c,\qquad c=30/7.
$$

The height is $(12-30/7)/3=(54/7)/3=18/7$. Section 5.8 certifies the fit. A different pair changes a prediction at one or more of the distinct inputs, so the square-gap identity there gives a strictly larger cost.

For MAE, take $a=c=4$. This gives predictions $[0,4,12]$ and residuals $[0,-4,0]$. Valid pulls $[2/3,-1,1/3]$ have sum zero and feature-weighted sum $-2/3+0+2/3=0$. This fit minimizes MAE. Both outer pulls lie strictly between $-1$ and 1. At either zero residual a supporting line with such a slope lies strictly below $|e|$ for any nonzero $e$. Consequently a tie must still fit both endpoints exactly, forcing $a=c=4$. The two objectives now choose different slopes, $30/7$ and 4.

> **Bridge to Chapter 7.** So far a prediction has been a number like a rent or a duration. A spam filter has a different job. It needs to express how likely an email is to be spam. We will turn an unrestricted score into a probability and derive a loss that rewards accurate probabilities.
