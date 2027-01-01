# Chapter 11 · The Perceptron and the Multilayer Perceptron (MLP)

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 3 · Neural Networks**

## 1. Why it matters in AI

Two light sensors watch a conveyor belt. Each reports **1** if a parcel blocks its beam and **0** if the beam is clear. An empty belt gives two zeros. A wide, centered parcel blocks both beams. A parcel far to one side blocks only one. The operator wants a warning light on if and only if the sensors disagree.

Try assigning the left sensor a number of votes and the right sensor another number. Add up the votes of the blocked sensors. Turn on the light if the total reaches a fixed target. Can you get the right decision for all four cases? You may even assign negative votes.

A **perceptron** is a decision rule of this kind. It multiplies each input by an adjustable number, adds the results and checks a cutoff. A **neural network** connects computing units so that one unit can use the results of others. A **multilayer perceptron**, or **MLP**, builds intermediate features in one or more stages before computing a final answer. Our conveyor needs only two intermediate numbers.

Chapter 10 used a matrix to change how we represented photos. Here we will learn what happens when the network applies a simple rule to each result before multiplying by another matrix.

### A real network that reads clothing images

The [official PyTorch example](https://github.com/pytorch/tutorials/blob/main/beginner_source/basics/quickstart_tutorial.py) trains an MLP on Fashion-MNIST, a collection of labeled clothing images. A **pixel** is a small cell in the image. The program puts the brightness values of a $28\times28$ grid of pixels into a list of $28\times28=784$ numbers. It computes 512 intermediate numbers, then another 512, then ten scores, one for each clothing category.

The network has to learn useful combinations of pixels from examples. A bright pixel on its own tells us little about whether we are looking at a sandal or a shirt. Where other bright pixels appear can change what that first pixel means.

On the belt, the first sensor being on calls for an alert when the second sensor is off. The very same reading calls for silence when the second is on. We can study that dependence with four rows of data.

> **Keep two questions separate.** Can any settings of the adjustable numbers produce the desired answers? If they can, will a particular training procedure find such settings?

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 A row of measurements and its label

A **feature** is a measured input. A **label** is the answer we want the model to give. A **binary** quantity takes one of two values, here 0 and 1. Write the two features as a row $x=(x_1,x_2)$, with the left reading first. The label $y$ is 1 when the light should come on.

A **truth table** lists the result of a rule for every possible set of binary inputs. **AND** means both inputs are 1. **OR** means at least one is 1. **Exclusive OR**, abbreviated **XOR**, means exactly one is 1. Our light implements XOR.

| Left $x_1$ | Right $x_2$ | AND | OR | XOR $y$ |
|:--:|:--:|:--:|:--:|:--:|
| 0 | 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 | 1 |
| 1 | 0 | 0 | 1 | 1 |
| 1 | 1 | 1 | 1 | 0 |

A **vector** is an ordered list of numbers. For vectors $x$ and $w$ of the same length $d$, the **dot product** multiplies corresponding entries and adds. An index $j$ counts entries and the symbol $\sum$ means to sum the indicated terms.

$$
x\cdot w=\sum_{j=1}^d x_jw_j
=x_1w_1+\cdots+x_dw_d.
$$

For $x=(1,0)$ and $w=(2,-3)$ this gives $1(2)+0(-3)=2$. The entry $w_j$ is a **weight**. It controls how much input $j$ contributes. A **bias** $b$ is an amount added once, even if every input is zero. Weights and biases are **parameters**, numbers held fixed for one prediction but adjustable during training.

With $b=-1$, the score $s=x\cdot w+b$ is $2-1=1$. Switching on the right sensor changes it to $2-3-1=-2$. The right sensor always changes this score by $-3$ when switched from 0 to 1. Ask what change XOR would need when the left sensor is off.

<!-- page -->

### 2.2 Turn several dot products into one multiplication

A **matrix** is a rectangular array. Its **shape** is the number of rows followed by the number of columns. The entry $W_{jr}$ of a matrix $W$ lies in row $j$, column $r$. We count from 1 in equations and from 0 in Python.

Put the weights for one computation in each column. To multiply a row by the matrix, take its dot product with each column. Try a row with two measurements and a matrix with three columns.

$$
x=(2,3),\qquad
W=\begin{bmatrix}
1&-2&0\\
4&1&-1
\end{bmatrix}.
$$

The inner sizes in $(1\times2)(2\times3)$ agree, so each dot product has two terms. The outer sizes give a $1\times3$ result.

$$
\begin{aligned}
xW&=(2(1)+3(4),\quad 2(-2)+3(1),\quad 2(0)+3(-1))\\
  &=(2+12,\quad -4+3,\quad 0-3)=(14,-1,-3).
\end{aligned}
$$

Add one bias per result. For $c=(-1,0,2)$,

$$
xW+c=(14-1,-1+0,-3+2)=(13,-1,-1).
$$

A **batch** is a group of examples processed together. Stack $n$ input rows to form $X$. The product $XW$ applies the same columns to each example. Adding $c$ to every row is called **broadcasting** in NumPy and PyTorch. With a second input row $(0,1)$, we get

$$
\begin{aligned}
XW&=\begin{bmatrix}2&3\\0&1\end{bmatrix}W
=\begin{bmatrix}14&-1&-3\\4&1&-1\end{bmatrix},\\
XW+c&=\begin{bmatrix}14-1&-1+0&-3+2\\4-1&1+0&-1+2\end{bmatrix}
=\begin{bmatrix}13&-1&-1\\3&1&1\end{bmatrix}.
\end{aligned}
$$

A **transpose**, written $W^\top$, swaps rows and columns. The first column of $W$ becomes the first row $(1,4)$ of $W^\top$. This will explain the weight layout in PyTorch.

<!-- page -->

### 2.3 Length, sign and a small change

The **squared length** of $u=(u_1,\ldots,u_d)$ is $u\cdot u$. Its **Euclidean norm**, written $\lVert u\rVert$, is the nonnegative square root. For $(3,4)$ the squared length is $9+16=25$ and the norm is 5. We will use length to bound how far the weights can get from their starting point.

The **absolute value** $|t|$ is a number’s distance from zero. It equals $t$ for $t\ge0$ and $-t$ otherwise. For example, $|-3|=3$ and $|3|=3$. The operation $\max(a,b)$ selects the larger number, returning the common value on a tie.

A **loss** is a cost assigned to the model’s answer. When a loss $L$ varies smoothly with one parameter $q$, its **derivative** measures the local rate of change. For a small nonzero change $\epsilon$, the slope between two nearby points is

$$
\frac{L(q+\epsilon)-L(q)}{\epsilon}.
$$

As $\epsilon$ approaches zero the limiting slope, when it exists, is $dL/dq$. For $L(q)=q^2$ the fraction becomes

$$
\frac{q^2+2q\epsilon+\epsilon^2-q^2}{\epsilon}
=\frac{\epsilon(2q+\epsilon)}{\epsilon}=2q+\epsilon,
$$

which approaches $2q$. A **partial derivative** $\partial L/\partial q$ varies $q$ while holding the other parameters fixed. The **gradient** collects these derivatives for all the parameters.

**Gradient descent** subtracts a positive step size $\eta$, called the learning rate, times each derivative. For $q=3$ and $\eta=0.1$ the new value is $3-0.1(6)=2.4$. The loss falls from $9$ to $2.4^2=5.76$.

The **chain rule** follows a change through several calculations. If $a$ changes by about $3$ times a small change in $q$, and $L$ changes by about $2$ times that change in $a$, the overall factor is $2(3)=6$. On a single path multiply the rates. When several paths contribute to the same change, add their contributions.

<!-- page -->

## 3. Intuition · A cut, two clerks and a fold

### 3.1 Try a straightedge

Draw one dot for each possible sensor reading. Put the left reading on the horizontal axis and the right reading on the vertical axis. Color a dot according to its desired answer. Imagine placing a straightedge so every alert lies on one side and every quiet case on the other.

![AND is separated by a line at input sum 1.5. The two same-label diagonals of the XOR square meet in the middle.](figures/ch11-corners.svg)

For AND, adding the readings gives 0, 1, 1 and 2. Only the last reaches 1.5. Sliding the straightedge a little in either direction still works.

For XOR, connect the two alerts by a segment. Connect the two quiet cases by another. Both pass through the center. If both ends of the first segment are on the alert side of a straight cut, the entire segment has to stay there. The second segment makes the opposite demand on the same center point.

> **Try it on paper.** Cover one corner of the XOR square. Separate the remaining three points. Reveal the missing point. Which decision breaks? Later we will use this observation to find the best possible accuracy of one perceptron.

<!-- page -->

### 3.2 Two clerks who report only a surplus

Imagine two clerks with identical copies of the readings. The first reports how much larger the left reading is than the right. If the left has no surplus, the clerk writes zero. The second does the same with the roles reversed.

Keeping a positive result and replacing anything negative by zero is called a **rectified linear unit**, or **ReLU**. Write $R(t)=\max(0,t)$. Each clerk applies this operation after subtracting. Call their two reports $h_1$ and $h_2$. Together they form a **hidden layer**, an intermediate stage whose values are computed inside the network.

![Two input readings travel through opposite signed weights to two ReLU units. The final score adds both reports and subtracts one half. A score of zero or higher turns the light on.](figures/ch11-network.svg)

Follow the arrows from $(0,1)$. The first clerk sees $0-1=-1$ and reports 0. The second sees $1-0=1$ and reports 1. Their total is 1. Subtracting $0.5$ leaves $0.5$, enough for an alert. For $(1,1)$ both differences vanish and the score is $-0.5$.

Why keep only a surplus? If both clerks handed in their signed differences, the total would always be $(x_1-x_2)+(x_2-x_1)=0$. The decision depends on an operation between the two rounds of arithmetic.

<!-- page -->

### 3.3 Move the points before drawing the line

The pair of reports is a new address for each observation. A list of features used to describe an example is a **representation**. The input representation records which beams are blocked. The new representation records the size and direction of the disagreement.

![In input coordinates the alert region has two pieces. In the hidden coordinates both agreeing inputs sit at the origin and one line separates that point from the two alerts.](figures/ch11-fold.svg)

Picture folding the input square until the two agreement corners touch, then marking that shared spot as zero. Here the arithmetic goes further. Every point on the agreement diagonal is sent to zero. On either side, just one report can be positive.

| Input | First report | Second report | Total |
|:--:|:--:|:--:|:--:|
| $(0,0)$ | 0 | 0 | 0 |
| $(0,1)$ | 0 | 1 | 1 |
| $(1,0)$ | 1 | 0 | 1 |
| $(1,1)$ | 0 | 0 | 0 |

This representation discards information. After reading $(0,0)$ in the report columns, nobody downstream can tell whether the belt was clear or both beams were blocked. That is harmless for XOR. It would be disastrous if the operator later asked for AND.

The shaded regions between the four input corners show what this rule would do with fractional readings. We have supplied labels only at the corners. In the mini project you will build a second network that agrees there and gives a different answer in the middle.

<!-- page -->

## 4. Formal definitions

### 4.1 A perceptron as a function

A **function** assigns one output to each allowed input. Write $\mathbb R$ for the real numbers and $\mathbb R^d$ for vectors with $d$ real entries. A **linear map** respects addition and multiplication by a scalar, so it must send zero to zero. A linear map followed by addition of a fixed offset is an **affine map**. The score $x\cdot w+b$ is affine. Its linear part is $x\cdot w$.

A **threshold** is a cutoff for a decision. We use the **step function**

$$
H(t)=
\begin{cases}
1 & \text{if }t\ge0,\\
0 & \text{if }t<0.
\end{cases}
$$

For an input $x\in\mathbb R^d$, weights $w\in\mathbb R^d$ and bias $b\in\mathbb R$, a **binary perceptron** computes

$$
s=x\cdot w+b,\qquad \hat y=H(s).
$$

The symbol $\hat y$ means the predicted label. A hat distinguishes it from the desired label $y\in\{0,1\}$. If the original question is whether $x\cdot w$ reaches a target $\theta$, subtract $\theta$ from both sides of $x\cdot w\ge\theta$. We get $x\cdot w-\theta\ge0$, so set $b=-\theta$.

A **classifier** assigns a category to each input. For $w\ne0$ the **decision boundary** of this classifier is the set of points where $x\cdot w+b=0$. Moving across this set changes the label. The points on it receive label 1 by convention. With $w=0$ the classifier is constant, including when $b=0$.

A labeled set is **linearly separable** if an affine score places all examples of class 1 on its positive side and all examples of class 0 on its negative side. We use strict signs in this definition. Section 5 shows why a perfect fit with ties can be made strict on a finite set.

<!-- page -->

### 4.2 The learning rule

The word “perceptron” also names a method for fitting the weights. An **online update** changes parameters after seeing a single example. One **epoch** is a pass through every example. In this chapter we visit rows in the same order each epoch.

For the current row $(x,y)$, predict with the old parameters and compute the signed error $e=y-\hat y$. A superscript $+$ on a parameter below means its new value. With fixed learning rate $\eta>0$, the **perceptron learning rule** is

$$
w^+=w+\eta e x,\qquad b^+=b+\eta e.
$$

| Truth $y$ | Prediction $\hat y$ | Error $e$ | Action |
|:--:|:--:|:--:|:--|
| 0 | 0 | 0 | Keep all parameters |
| 0 | 1 | $-1$ | Subtract $\eta x$ and $\eta$ |
| 1 | 0 | $+1$ | Add $\eta x$ and $\eta$ |
| 1 | 1 | 0 | Keep all parameters |

Both changes use the same error. The score on the next row uses both new values. An epoch with zero mistakes certifies that one fixed set of parameters classified all rows correctly. Set an epoch limit as well, since some problems never produce such a pass.

The **accuracy** of a fixed classifier on $n>0$ rows is the number of correct predictions divided by $n$. Use $i$ to index examples, and write $\mathbf 1[E]$ for the **indicator** of a statement $E$, equal to 1 when true and 0 when false.

$$
\text{accuracy}=\frac1n\sum_{i=1}^n\mathbf 1[\hat y_i=y_i].
$$

Accuracy at the end of an epoch uses the final parameters on every row. The mistake count during the epoch came from a succession of different parameter settings. We will see a pass with two mistakes that ends with only one correct prediction out of four.

<!-- page -->

### 4.3 From units to layers

A **unit** computes a number from its inputs. Its **preactivation** is the weighted sum plus bias. An **activation function** transforms that number. The result is the unit’s **activation**. A **layer** groups units operating on the same input. A **dense** or **fully connected** layer supplies a weight from each input to each unit, even if a weight happens to be zero.

A **feedforward network** sends results through a sequence of computations with no loops. A **hidden layer** computes features used inside the network. An **output layer** produces the scores used to answer the task. Here an MLP is a feedforward network of dense layers with at least one hidden layer and a nonlinear activation between affine maps. A function is **nonlinear** in our discussion if it cannot be written as a single affine map.

The original threshold unit uses $H$. Modern MLPs often use different activations. Our hidden units use $R(t)=\max(0,t)$. Its slope is zero on the negative side and one on the positive side. A single affine function has a constant slope, so $R$ is nonlinear.

With input width $d$ and hidden width $k$ (the number of hidden units), one hidden layer gives the **forward pass**, the steps from input to prediction,

$$
a=xW+c,\qquad h=R(a),\qquad s=h\cdot v+b,\qquad \hat y=H(s).
$$

| Symbol | Contents | Size for one input |
|:--|:--|:--|
| $x$ | Input features | $d$ entries |
| $W$ | Input-to-hidden weights | $d\times k$ |
| $c$ | Hidden biases | $k$ entries |
| $a$, $h$ | Values before and after ReLU | $k$ each |
| $v$ | Hidden-to-output weights | $k$ entries |
| $b$, $s$ | Output bias and score | One number each |

Apply $R$ to each entry separately. Column $r$ of $W$ feeds unit $r$. In full, for $r=1,\ldots,k$,

$$
a_r=c_r+\sum_{j=1}^d x_j W_{jr},\qquad
h_r=R(a_r),\qquad s=b+\sum_{r=1}^k h_r v_r.
$$

<!-- page -->

### 4.4 A batch, a second hidden layer and multiple outputs

Let $X$ have shape $n\times d$. Row $i$ is the input for example $i$. Each row of $A$ holds one preactivation vector $a$ and each row of $U$ holds one hidden vector $h$. The output scores form a length-$n$ vector $\mathbf s$.

$$
A=XW+c,\qquad U=R(A),\qquad \mathbf s=Uv+b.
$$

Here $Uv$ means dot each row of $U$ with $v$. We add $c$ to every row of $XW$ and $b$ to every output score. The resulting shapes are $n\times k$, $n\times k$ and $n$ entries. Changing the batch size changes how many rows we process. It leaves the number of stored weights unchanged.

To add another hidden layer of width $m$, use a matrix $B$ of shape $k\times m$ and a bias row $f$ of length $m$. Its output is $R(UB+f)$. The next layer now needs $m$ input weights per unit. This is how the clothing example turns its first 512 numbers into a second set of 512.

For $K$ output categories, a last hidden vector $h$ of length $k$ can produce $K$ scores at once. Replace $v$ by a $k\times K$ matrix $V$ and the scalar bias $b$ by a length-$K$ row $\beta$. The result is $hV+\beta$. A common prediction is the category with the highest score, with a fixed rule to break ties. Our two-category problem needs only one score because it compares that score with zero.

**Depth** counts stages of computation. We count affine layers with trainable parameters. Thus a $2\to2\to1$ network has depth two, one hidden layer and one output layer. The input merely supplies values. Some diagrams count it as a third layer, so writing the widths removes ambiguity.

> **Where are the parameters?** The trainable objects for our binary MLP are $W,c,v,b$. The arrays $A,U,\mathbf s$ depend on the batch. They are computed afresh when new readings arrive.

<!-- page -->

### 4.5 A cost for training the MLP

Changing a score from $-6$ to $-0.1$ leaves a step prediction at zero. For a positive example that change is useful. To reward it, interpret the raw score $s$ as a **logit**, the natural logarithm of the odds of label 1. For a model probability $p$ strictly between zero and one, the odds are $p/(1-p)$.

The **exponential** $e^s$ uses the constant $e\approx2.71828$. The **natural logarithm** $\ln$ reverses this operation. Here $e$ in an exponential denotes the constant, distinct from the signed error used in the perceptron update. Solving for $p$ gives the **sigmoid** function from Chapter 7.

$$
\begin{aligned}
s&=\ln\frac{p}{1-p}
&\Longrightarrow\qquad e^s&=\frac{p}{1-p},\\
e^s(1-p)&=p
&\Longrightarrow\qquad e^s&=p+pe^s,\\
e^s&=p(1+e^s)
&\Longrightarrow\qquad p&=\frac{e^s}{1+e^s}=\frac1{1+e^{-s}}=\sigma(s).
\end{aligned}
$$

Since $e^s$ increases with $s$ and equals 1 at zero, $p\ge1/2$ exactly when $2e^s\ge1+e^s$, or $s\ge0$. Our decision rule therefore remains $H(s)$.

**Binary cross-entropy** (BCE) charges the negative logarithm of the probability assigned to the true label. For one row, write $\ell$ for that cost. For a batch, write $L$ for the mean.

$$
\ell(s,y)=-y\ln p-(1-y)\ln(1-p),\qquad
L=\frac1n\sum_{i=1}^n\ell(s_i,y_i).
$$

When $y=1$ only $-\ln p$ remains. When $y=0$ only $-\ln(1-p)$ remains. A correct decision can have positive cost. For example, $p=0.6$ on a positive row is correct yet costs $-\ln0.6\approx0.511$. We train on the scores and save the threshold for measuring decisions.

<!-- page -->

## 5. Step-by-step derivations

### 5.1 What a perceptron can draw

With two features the boundary obeys $w_1x_1+w_2x_2+b=0$. When $w_2\ne0$, subtract $w_1x_1$ and $b$, then divide by $w_2$.

$$
w_2x_2=-w_1x_1-b
\quad\Longrightarrow\quad
x_2=-\frac{w_1}{w_2}x_1-\frac{b}{w_2}.
$$

This is a line with slope $-w_1/w_2$ and vertical intercept $-b/w_2$. If $w_2=0$ but $w_1\ne0$, we have the vertical line $x_1=-b/w_1$. In more dimensions the same one-equation boundary is called a **hyperplane**. Each side is a **half-space**.

To check the straightedge argument, take two points $u$ and $z$ and a fraction $0\le\lambda\le1$. A point $\lambda$ of the way from $u$ to $z$ is $u+\lambda(z-u)=(1-\lambda)u+\lambda z$. Its score is

$$
\begin{aligned}
s((1-\lambda)u+\lambda z)
 &=(1-\lambda)u\cdot w+\lambda z\cdot w+b\\
 &=(1-\lambda)u\cdot w+\lambda z\cdot w+(1-\lambda)b+\lambda b\\
 &=(1-\lambda)s(u)+\lambda s(z).
\end{aligned}
$$

The two coefficients are nonnegative and add to 1. If both scores are nonnegative, so is their weighted average. If both are strictly negative, the average is strictly negative. That is why the midpoint of an alert segment cannot also be the midpoint of a quiet segment.

**What about ties?** Suppose a finite set is classified correctly and has at least one negative example. Let $\delta$ be the smallest value of $-s_i$ among negative examples. Each is strictly positive, so $\delta>0$. Increase $b$ by $\delta/2$. Every negative score stays at most $-\delta+\delta/2=-\delta/2<0$. Every positive score becomes at least $\delta/2>0$. If every example is positive, a constant score of 1 already suffices. This proves the strict separation claim.

<!-- page -->

### 5.2 Build the two-unit solution

Start with the quantity we wish to measure. For a binary pair the absolute difference is zero when they agree and one when they differ. To make it from ReLUs, let $t=x_1-x_2$. Reversing the order gives $x_2-x_1=-t$.

* If $t>0$, then $R(t)=t$ and $R(-t)=0$. Their sum is $t=|t|$.
* If $t=0$, both reports are zero, so their sum is $0=|t|$.
* If $t<0$, then $R(t)=0$ and $R(-t)=-t$. Their sum is $-t=|t|$.

Thus $R(t)+R(-t)=|t|$ for every real $t$. Put the coefficients of $t$ and $-t$ in columns, with a zero bias for each. Give both reports weight 1 and set the output bias to $-1/2$.

$$
W=\begin{bmatrix}1&-1\\-1&1\end{bmatrix},
\quad c=(0,0),\quad v=(1,1),\quad b=-\tfrac12.
$$

Substitution shows every stage of the forward pass.

$$
\begin{aligned}
a&=(x_1(1)+x_2(-1)+0,\ x_1(-1)+x_2(1)+0)\\
 &=(x_1-x_2,x_2-x_1),\\
h&=(R(x_1-x_2),R(x_2-x_1)),\\
s&=1h_1+1h_2-\tfrac12=|x_1-x_2|-\tfrac12.
\end{aligned}
$$

Equal bits score $0-1/2=-1/2$. Unequal bits score $1-1/2=1/2$. Applying $H$ gives XOR.

More generally, for $s=|x_1-x_2|+b$, quiet cases require $b<0$ and alerts require $1+b\ge0$. All $-1\le b<0$ work. At $b=-1/2$ both kinds are equally far in score from zero. The weights above are a **construction**, an explicit witness that a solution exists. We have performed no training.

**Could we use step units throughout?** On the four binary inputs, set $u_1=H(x_1+x_2-1/2)$ and $u_2=H(x_1+x_2-3/2)$. These compute OR and AND. For input sums 0, 1 and 2 the pairs $(u_1,u_2)$ are $(0,0)$, $(1,0)$ and $(1,1)$ respectively. Subtracting gives 0, 1 and 0. The final perceptron $H(u_1-u_2-1/2)$ therefore computes XOR. We will see why training with derivatives favors an intermediate function that has a nonzero slope somewhere.

<!-- page -->

### 5.3 Why a single affine score fails

Assume for a moment that some weights $w_1,w_2$ and bias $b$ solve XOR. Evaluate $w_1x_1+w_2x_2+b$ at each corner. The tie rule determines which inequalities are strict.

| Input | Required label | Necessary condition |
|:--:|:--:|:--|
| $(0,0)$ | 0 | $b<0$ |
| $(0,1)$ | 1 | $w_2+b\ge0$ |
| $(1,0)$ | 1 | $w_1+b\ge0$ |
| $(1,1)$ | 0 | $w_1+w_2+b<0$ |

Add the two alert constraints.

$$
(w_2+b)+(w_1+b)\ge0+0
\quad\Longrightarrow\quad w_1+w_2+2b\ge0.
$$

Now add the quiet constraints.

$$
b+(w_1+w_2+b)<0+0
\quad\Longrightarrow\quad w_1+w_2+2b<0.
$$

The very same number would have to be both nonnegative and negative. This contradiction excludes every real choice of the parameters. It does not depend on a learning rate, a starting point or the number of passes through the data.

**How close can we get?** A failed four-row table has at most three correct rows. The OR score $x_1+x_2-1/2$ takes values $-1/2,1/2,1/2,3/2$. It fails only on $(1,1)$. Therefore the best possible accuracy of a single perceptron on these four equally weighted inputs is exactly $3/4$.

**Which assumption did we use?** The score was affine in the two raw readings. If an engineer supplies $x_1x_2$ as a third feature, use weights $(1,1,-2)$ and bias $-1/2$. The product vanishes in the first three rows. On the last row the score falls from $3/2$ to $3/2-2=-1/2$. One perceptron can solve the problem in those three coordinates. Computing the extra feature has already changed the representation.

<!-- page -->

### 5.4 Can a smaller network get away with it?

**First try more affine layers.** Remove the hidden ReLU. The hidden feature $h_r$ is now $c_r+\sum_{j=1}^d x_jW_{jr}$. Expand the score with all finite sums visible.

$$
\begin{aligned}
s
 &=b+\sum_{r=1}^k h_rv_r\\
 &=b+\sum_{r=1}^k\left(c_r+\sum_{j=1}^d x_jW_{jr}\right)v_r\\
 &=b+\sum_{r=1}^k c_rv_r+\sum_{r=1}^k\sum_{j=1}^d x_jW_{jr}v_r\\
 &=\left(b+\sum_{r=1}^k c_rv_r\right)
   +\sum_{j=1}^d x_j\left(\sum_{r=1}^k W_{jr}v_r\right).
\end{aligned}
$$

The first parenthesis is one bias. Each second parenthesis is one weight on $x_j$. Reordering a finite sum changes no terms. Apply the same substitution to each output of any two adjacent affine layers. Repeating this replacement reduces any purely affine stack to one affine map.

**Next try just one ReLU.** Suppose there is no direct path from input to output. Write $t=x\cdot w+c_1$ for the only hidden input, so $s=v_1R(t)+b$.

* If $v_1=0$, the decision is constant.
* If $v_1>0$, an alert needs $R(t)\ge-b/v_1$. When this cutoff is nonpositive every input passes. Otherwise the condition reduces to $t\ge-b/v_1$.
* If $v_1<0$, division reverses the inequality. We need $R(t)\le-b/v_1$. A negative cutoff rejects every input. A nonnegative cutoff gives precisely $t\le-b/v_1$.

Every nonconstant case gives a single affine threshold. The last case can be written $-t-b/v_1\ge0$. None solves XOR. Section 5.2 therefore uses the fewest hidden units for a one-hidden-layer ReLU network of this form. A direct input-to-output connection would change the question.

<!-- page -->

### 5.5 Derive a correction that helps the mistaken row

We want a rule that increases the score after a missed alert and decreases it after a false alarm. On a mistake, $e=y-\hat y$ gives just the required direction, $+1$ or $-1$.

Write $\Delta$ for a change, the new value minus the old value. Changing a weight by $\Delta w_j$ changes the row’s score by $x_j\Delta w_j$. Choose $\Delta w_j=\eta e x_j$. The contribution then becomes $\eta e x_j^2$, which can never point against $e$. The bias is like a weight on a constant input 1, so take $\Delta b=\eta e$. This choice gives the learning rule of Section 4.2.

Let $s^+$ be the score of this same row immediately after updating.

$$
\begin{aligned}
s^+ &= x\cdot(w+\eta e x)+(b+\eta e)\\
    &= x\cdot w+\eta e(x\cdot x)+b+\eta e\\
    &= (x\cdot w+b)+\eta e(\lVert x\rVert^2+1),\\
s^+-s &=\eta e(\lVert x\rVert^2+1).
\end{aligned}
$$

The last factor is at least 1. Even the row of all zeros gets a correction through the bias. An improvement in the required direction might still fall short of crossing zero. For example, a positive row with score $-8$, squared length 2 and $\eta=1$ moves to $-8+3=-5$.

Now evaluate a different row $z$ after the same update.

$$
\begin{aligned}
s^+(z)-s(z)
 &=z\cdot(w+\eta e x)+b+\eta e-(z\cdot w+b)\\
 &=z\cdot w+\eta e(z\cdot x)+b+\eta e-z\cdot w-b\\
 &=\eta e(z\cdot x+1).
\end{aligned}
$$

A missed alert on $x=(1,0)$ with $\eta=1$ raises the score of $z=(0,1)$ by $0+1=1$, entirely through the bias. If $z$ was a quiet case with score $-1$, it now scores 0 and produces a false alarm. To know whether learning eventually stops, we need an argument covering all the updates together.

<!-- page -->

### 5.6 Why a separable training set gives finitely many mistakes

This proof is a useful bridge between geometry and training. It concerns the perceptron update, with a finite nonempty training set, zero starting parameters, a constant $\eta>0$ and exact arithmetic.

**Step 1. Include the bias in the dot product.** Append a 1 to each input and append the bias to the weights. Call the extended row $z_i=(x_i,1)$ and the extended parameters $q=(w,b)$. Their dot product is $w\cdot x_i+b$. Encode each label as a sign $t_i=2y_i-1$, which gives $-1$ for class 0 and $+1$ for class 1.

On a mistake, $y_i-\hat y_i=t_i$. A missed positive gives a negative score, which stays negative after multiplication by $+1$. A mistaken negative gives a nonnegative score, which becomes nonpositive after multiplication by $-1$. Hence

$$
t_i(q\cdot z_i)\le0,\qquad q^+=q+\eta t_i z_i.
$$

**Step 2. Suppose a separator exists.** Take parameters that give strictly correct signs. Divide them by their positive norm to obtain a vector $u$ with $\lVert u\rVert=1$. This rescaling preserves all signs. Define two numbers using the smallest and largest values across the data.

$$
\gamma=\min_i t_i(u\cdot z_i),\qquad B=\max_i\lVert z_i\rVert.
$$

The **margin** $\gamma$ here is the smallest signed score for a unit-length separator in the extended space. Finitely many strictly positive signed scores give $\gamma>0$. The number $B$ bounds every extended input length.

**Step 3. Measure progress toward $u$.** The dot product with $u$ changes on a mistake by

$$
\begin{aligned}
q^+\cdot u&=(q+\eta t_i z_i)\cdot u\\
&=q\cdot u+\eta t_i(z_i\cdot u)\ge q\cdot u+\eta\gamma.
\end{aligned}
$$

Index the parameter vector by the number of mistakes. Starting from $q_0=0$, after one mistake $q_1\cdot u\ge\eta\gamma$, after two $q_2\cdot u\ge2\eta\gamma$, and after $M$ mistakes $q_M\cdot u\ge M\eta\gamma$. Correct rows leave the parameters unchanged.

<!-- page -->

### 5.6 continued · Put an upper limit on progress

**Step 4. Bound the squared length.** Expand the dot product of the new parameter vector with itself. The two mixed terms are equal, $t_i^2=1$, and the mistake condition makes the mixed terms nonpositive.

$$
\begin{aligned}
\lVert q^+\rVert^2
&=(q+\eta t_i z_i)\cdot(q+\eta t_i z_i)\\
&=q\cdot q+2\eta t_i(q\cdot z_i)+\eta^2t_i^2(z_i\cdot z_i)\\
&\le \lVert q\rVert^2+\eta^2\lVert z_i\rVert^2
\le \lVert q\rVert^2+\eta^2 B^2.
\end{aligned}
$$

Start with zero and add at most $\eta^2 B^2$ for each mistake. This gives $\lVert q_M\rVert^2\le M\eta^2 B^2$.

**Step 5. Compare the bounds.** For any $q$, put $a=q\cdot u$. A squared length is nonnegative. Since $u\cdot u=1$,

$$
\begin{aligned}
0&\le\lVert q-au\rVert^2
=q\cdot q-2a(q\cdot u)+a^2(u\cdot u)\\
&=\lVert q\rVert^2-2a^2+a^2=\lVert q\rVert^2-a^2.
\end{aligned}
$$

Thus $(q\cdot u)^2\le\lVert q\rVert^2$. Our progress bound is nonnegative, so squaring preserves its direction. Combine all three inequalities.

$$
M^2\eta^2\gamma^2\le(q_M\cdot u)^2\le\lVert q_M\rVert^2
\le M\eta^2 B^2.
$$

If $M=0$ there is nothing to bound. Otherwise divide by $M\eta^2>0$, giving $M\gamma^2\le B^2$. Dividing by $\gamma^2>0$ yields the **perceptron mistake bound**

$$
M\le \frac{B^2}{\gamma^2}.
$$

Repeated full passes must eventually include a mistake-free one, because each unsuccessful pass spends at least one of finitely many possible mistakes. For XOR the missing ingredient is $u$. For an MLP trained by gradient descent the update itself is different. Neither case receives this guarantee.

<!-- page -->

### 5.7 Why the MLP trains on scores

The step function is flat on each side of zero. Its derivative is zero there, and at the jump there is no derivative. A small change in any weight usually has no effect on a hard decision. The perceptron rule handles this by acting directly on mistakes. For an MLP we want to trace a score change all the way back to each hidden weight.

Begin with one row. From $p=e^s/(1+e^s)$,

$$
1-p=\frac{1+e^s}{1+e^s}-\frac{e^s}{1+e^s}=\frac1{1+e^s}.
$$

A logarithm turns division into subtraction, and $\ln 1=0$. Therefore $\ln p=s-\ln(1+e^s)$ and $\ln(1-p)=-\ln(1+e^s)$. Substitute into BCE.

$$
\begin{aligned}
\ell(s,y)
 &=-y[s-\ln(1+e^s)]-(1-y)[-\ln(1+e^s)]\\
 &=-ys+y\ln(1+e^s)+(1-y)\ln(1+e^s)\\
 &=-ys+[y+1-y]\ln(1+e^s)=\ln(1+e^s)-ys.
\end{aligned}
$$

The derivative of $e^s$ is $e^s$. For positive $r$, the derivative of $\ln r$ is $1/r$. Chain these rates, holding the label fixed.

$$
\frac{\partial\ell}{\partial s}
=\frac{1}{1+e^s}(0+e^s)-y
=\frac{e^s}{1+e^s}-y=p-y.
$$

In a mean over $n$ examples only the $i$th term uses the $i$th score directly. Let $g_i$ denote the derivative with respect to that score.

$$
g_i=\frac{\partial L}{\partial s_i}
=\frac{\sigma(s_i)-y_i}{n}.
$$

On a positive row this is negative, so reducing loss favors a higher score. On a negative row the derivative is positive. Even a correctly classified row can still send a signal. A score of zero on a positive example gives $g_i=-1/(2n)$ despite the correct prediction.

<!-- page -->

### 5.8 Trace the signal through one hidden layer

In **backpropagation** we reuse derivatives from later operations to find derivatives for earlier ones. Chapter 13 develops the method in full. Here we need four formulas, one per parameter group. Use $i$ for a row, $j$ for an input and $r$ for a hidden unit. For that row,

$$
A_{ir}=c_r+\sum_{j=1}^d X_{ij}W_{jr},\quad
U_{ir}=R(A_{ir}),\quad s_i=b+\sum_{r=1}^k U_{ir}v_r.
$$

**Output bias and weights.** Changing $b$ by one changes each score by one. The coefficient of $v_r$ in $s_i$ is $U_{ir}$. Since each parameter affects all rows, add the paths through those scores.

$$
\begin{aligned}
\frac{\partial L}{\partial b}
 &=\sum_{i=1}^n g_i\frac{\partial s_i}{\partial b}
 =\sum_{i=1}^n g_i(1)=\sum_{i=1}^n g_i,\\
\frac{\partial L}{\partial v_r}
 &=\sum_{i=1}^n g_i\frac{\partial s_i}{\partial v_r}
 =\sum_{i=1}^n g_i U_{ir}.
\end{aligned}
$$

**Each hidden value.** A change in $U_{ir}$ reaches only score $s_i$, with multiplier $v_r$. Thus $\partial L/\partial U_{ir}=g_i v_r$. To go back one more operation, take the derivative of ReLU. For $A_{ir}<0$ the output is the constant 0, giving slope 0. For $A_{ir}>0$ the output is $A_{ir}$, giving slope 1.

At $A_{ir}=0$ the left and right slopes disagree. We choose a backward multiplier of zero there, matching PyTorch. Define a **mask** $D_{ir}=\mathbf 1[A_{ir}>0]$, an array of zeros and ones that switches contributions off or on. Write $G_{ir}$ for the resulting signal.

$$
G_{ir}=(g_i v_r)D_{ir}.
$$

Away from the corner $G_{ir}=\partial L/\partial A_{ir}$. At a corner the formula specifies a convention. When $v_r=0$, even an active unit sends no signal to its incoming weights on this step.

<!-- page -->

### 5.8 continued · Shared weights and shapes

**Hidden bias and weights.** In $A_{ir}$ the coefficient of $c_r$ is 1 and the coefficient of $W_{jr}$ is $X_{ij}$. These parameters feed no other hidden column directly. Add their contributions over rows.

$$
\begin{aligned}
\frac{\partial L}{\partial c_r}
 &=\sum_{i=1}^n G_{ir}\frac{\partial A_{ir}}{\partial c_r}
 =\sum_{i=1}^n G_{ir},\\
\frac{\partial L}{\partial W_{jr}}
 &=\sum_{i=1}^n G_{ir}\frac{\partial A_{ir}}{\partial W_{jr}}
 =\sum_{i=1}^n G_{ir}X_{ij}.
\end{aligned}
$$

Let $\nabla$ with a subscript mean the collection of derivatives with respect to the named parameter. The $(j,r)$ entry of $X^\top G$ is $\sum_i (X^\top)_{ji}G_{ir}=\sum_i X_{ij}G_{ir}$. The $r$th entry of $U^\top g$ is $\sum_i U_{ir}g_i$. These are precisely the sums above.

| Parameter | Gradient calculation | Shape |
|:--|:--|:--|
| $W$ | $\nabla_W L=X^\top G$ | $d\times k$ |
| $c$ | Sum $G$ down the rows | $k$ |
| $v$ | $\nabla_v L=U^\top g$ | $k$ |
| $b$ | Sum all entries of $g$ | Scalar |

We divided by $n$ when computing $g_i$. That factor travels through every path. Taking another mean over rows would divide the update by $n$ again.

**One simultaneous step.** Compute all four gradients from the same forward pass. For each parameter group $P$ in $W,c,v,b$, set $P^+=P-\eta\nabla_P L$. The calculation of $G$ must use the old $v$. Replacing $v$ too early sends a signal through weights that did not produce the scores we just evaluated.

> **A diagnostic.** If $v$ starts at zero, the first step can change $v$ and $b$. The hidden parameters must stand still. Our first hand calculation of a batch update will use exactly this test.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — Give the light a different job

Suppose the light should indicate a wide parcel, so the operator requests AND. Both sensors get weight 1. Which biases work? Can we change just the bias to get OR?

**Step 1. Find all the scores.** Substitute each row into $s=x_1+x_2+b$. For AND every row except the last must score strictly below zero.

| Input | Score | Condition for AND |
|:--:|:--:|:--|
| $(0,0)$ | $0+0+b=b$ | $b<0$ |
| $(0,1)$ | $0+1+b=1+b$ | $b<-1$ |
| $(1,0)$ | $1+0+b=1+b$ | $b<-1$ |
| $(1,1)$ | $1+1+b=2+b$ | $b\ge-2$ |

**Step 2. Intersect the conditions.** The stricter upper limit $b<-1$ already implies $b<0$. The complete range is $-2\le b<-1$. With $b=-1.5$ the scores are $-1.5,-0.5,-0.5,0.5$. Only the last is positive. The boundary is $x_2=1.5-x_1$.

**Step 3. Check the endpoints.** At $b=-2$ the last score is zero, so it still passes. At $b=-1$ the two middle scores are zero. They now pass too, so AND fails.

**Step 4. Ask for OR.** The first row still needs $b<0$. Both middle rows need $1+b\ge0$, so $b\ge-1$. The last row needs $b\ge-2$, already ensured by $b\ge-1$. Therefore $-1\le b<0$ gives OR. Choosing $b=-0.5$ moves the boundary to $x_2=0.5-x_1$.

The two lines are parallel. Moving the bias changes which sums qualify. It cannot accept a sum of 1 while rejecting a sum of 2 with these positive weights. The proof in Section 5.3 explains why even changing both weights cannot yield XOR.

<!-- page -->

### Example 2 · Easy to medium — Learn AND from mistakes

Start with $w=(0,0)$, $b=0$, $\eta=1$. Visit $00,01,10,11$ in that order, using two digits as shorthand for the two readings. The targets are $0,0,0,1$. Write the state as $(w_1,w_2,b)$. The change on a row is $e(x_1,x_2,1)$.

**First pass.** At $00$ the score is zero. The prediction is 1, the label is 0 and $e=-1$. The new state is $(0,0,0)-(0,0,1)=(0,0,-1)$. Both single-beam rows now score $-1$ and are correctly quiet. At $11$ the score is $0+0-1=-1$, so $e=1$. Add $(1,1,1)$ to obtain $(1,1,0)$.

The two mistakes during this pass are easy to count. Freeze the final state and the scores are now $0,1,1,2$. All four rows turn the light on. Only the last prediction is correct.

**Second pass.** Each score in the table uses the state left by the preceding row.

| Row | Score before update | $e$ | Change | State after visit |
|:--|:--|--:|:--|:--|
| 00 | $0$ | $-1$ | $(0,0,-1)$ | $(1,1,-1)$ |
| 01 | $1-1=0$ | $-1$ | $(0,-1,-1)$ | $(1,0,-2)$ |
| 10 | $1-2=-1$ | 0 | $(0,0,0)$ | $(1,0,-2)$ |
| 11 | $1+0-2=-1$ | 1 | $(1,1,1)$ | $(2,1,-1)$ |

The number of mistakes rose from two to three. The bound in Section 5.6 limits the total, without promising improvement on every pass. We will finish the computation before comparing it with the bound.

<!-- page -->

### Example 2 continued · Reach a fixed classifier

Each row below represents a pass. Read the four visit scores left to right. Update immediately after a mistaken prediction. The errors tell us exactly which signed input rows to add.

| Pass | Visit scores for 00, 01, 10, 11 | Errors in that order | Final state |
|:--:|:--|:--|:--|
| 3 | $-1,0,0,-2$ | $0,-1,-1,1$ | $(2,1,-2)$ |
| 4 | $-2,-1,0,-1$ | $0,0,-1,1$ | $(2,2,-2)$ |
| 5 | $-2,0,-1,0$ | $0,-1,0,0$ | $(2,1,-3)$ |
| 6 | $-3,-2,-1,0$ | $0,0,0,0$ | $(2,1,-3)$ |

Work through the changed states to check the table.

* Pass 3 starts at $(2,1,-1)$. Subtract $(0,1,1)$ to get $(2,0,-2)$, then subtract $(1,0,1)$ to get $(1,0,-3)$. Add $(1,1,1)$ to get $(2,1,-2)$.
* Pass 4 subtracts $(1,0,1)$ to get $(1,1,-3)$, then adds $(1,1,1)$ to get $(2,2,-2)$.
* Pass 5 subtracts $(0,1,1)$, giving $(2,1,-3)$. The final positive row scores $2+1-3=0$ and passes.
* Pass 6 certifies this same state on all four rows. The total is $2+3+3+2+1+0=11$ mistakes.

**Check the theorem.** Use $(2,2,-3)$ as a strictly separating reference. Its scores are $-3,-1,-1,1$. The norm of this parameter vector is $\sqrt{4+4+9}=\sqrt{17}$. Divide by that length to obtain the unit separator. The smallest signed score becomes $\gamma=1/\sqrt{17}$. The longest extended input is $(1,1,1)$, so $B^2=3$. We obtain $B^2/\gamma^2=3/(1/17)=51$. The actual 11 mistakes fit below that upper bound.

<!-- page -->

### Example 3 · Medium — Catch the XOR cycle

Keep the same row order, starting state and learning rate. Change only the labels to $0,1,1,0$. The state still lists both weights followed by the bias.

| Pass | Row | Score | $e$ | State after visit |
|:--:|:--|:--|--:|:--|
| 1 | 00 | $0$ | $-1$ | $(0,0,-1)$ |
| 1 | 01 | $0-1=-1$ | 1 | $(0,1,0)$ |
| 1 | 10 | $0+0=0$ | 0 | $(0,1,0)$ |
| 1 | 11 | $0+1+0=1$ | $-1$ | $(-1,0,-1)$ |
| 2 | 00 | $-1$ | 0 | $(-1,0,-1)$ |
| 2 | 01 | $0-1=-1$ | 1 | $(-1,1,0)$ |
| 2 | 10 | $-1+0=-1$ | 1 | $(0,1,1)$ |
| 2 | 11 | $0+1+1=2$ | $-1$ | $(-1,0,0)$ |

**Third pass.** At $00$ the score is 0, so subtract $(0,0,1)$ from $(-1,0,0)$. We land at $(-1,0,-1)$. Look at the state immediately after $00$ in pass 2. It is identical, and the next row is again $01$.

The remaining three changes are therefore identical too. Add $(0,1,1)$ to reach $(-1,1,0)$, add $(1,0,1)$ to reach $(0,1,1)$, then subtract $(1,1,1)$ to return to $(-1,0,0)$. The third pass made four mistakes.

Every later pass starts with this same state, the same row order and the same rule. The full sequence repeats forever. The fixed state at the end predicts $1,1,0,0$, scoring two out of four. We already know that OR can get three.

> **What the trace proves.** This particular run cycles. The impossibility proof is stronger because it covers every possible set of weights. A failed run by itself cannot establish an architectural limit.

<!-- page -->

### Example 4 · Medium — Read a network whose columns differ

A colleague hands you a network. Without assuming that it computes XOR, determine its four decisions.

$$
W=\begin{bmatrix}1&-2\\-1&1\end{bmatrix},\qquad
c=(0,0),\quad v=(1,2),\quad b=-\tfrac12.
$$

**Step 1. Read the columns.** The first hidden input is $a_1=1x_1-1x_2$. The second is $a_2=-2x_1+1x_2$. For $(1,1)$ the two values are $1-1=0$ and $-2+1=-1$.

**Step 2. Keep the positive parts.** At $(1,1)$ both outputs are zero, so the score is $1(0)+2(0)-1/2=-1/2$. Repeat the calculation on each row.

| Input | $a$ | $h$ | $s=h_1+2h_2-1/2$ | $\hat y$ |
|:--|:--|:--|:--|--:|
| 00 | $(0,0)$ | $(0,0)$ | $0+0-0.5=-0.5$ | 0 |
| 01 | $(-1,1)$ | $(0,1)$ | $0+2-0.5=1.5$ | 1 |
| 10 | $(1,-2)$ | $(1,0)$ | $1+0-0.5=0.5$ | 1 |
| 11 | $(0,-1)$ | $(0,0)$ | $0+0-0.5=-0.5$ | 0 |

So this is also XOR. The two alerts have different scores. Equal decisions need not imply equal scores.

**Step 3. Test a mistaken transpose.** If you read the rows as units, then $a_1=x_1-2x_2$ and $a_2=-x_1+x_2$. All four decisions still happen to agree. Try the fractional input $(0.75,0.25)$. The intended hidden inputs are $(0.5,-1.25)$, giving $s=0.5-0.5=0$. The transposed version gives $(0.25,-0.5)$ and $s=0.25-0.5=-0.25$. Even the decisions now differ. Test intermediate values as well as final labels.

<!-- page -->

### Example 5 · Medium — Count the parameters in a real MLP

The clothing model has widths $784\to512\to512\to10$. How many numbers can training adjust? What happens to this count when the program sends 64 images through at once?

**One layer.** With $d$ inputs and $k$ output units we need $d$ weights per unit. That makes $dk$ weights. There is one bias per unit, giving $dk+k=(d+1)k$ parameters. Reordering pixels into a row and applying an ordinary ReLU introduce no adjustable numbers.

**First hidden layer.** The weight count is

$$
784(512)=784(500)+784(12)=392000+9408=401408.
$$

Add 512 biases to get $401408+512=401920$.

**Second hidden layer.** Each of 512 units now reads 512 values.

$$
512(512)=512(500)+512(12)=256000+6144=262144.
$$

Add 512 biases to get $262144+512=262656$.

**Output layer.** Each of ten categories has 512 weights and a bias. That gives $512(10)+10=5120+10=5130$.

**Total.** Combine the three counts.

$$
401920+262656+5130=664576+5130=669706.
$$

A batch of 64 images has shape $64\times784$ after rearranging pixels. The two hidden outputs each have shape $64\times512$. The last layer returns $64\times10$ scores. We need storage for those values, but the 669,706 parameters are shared by all 64 images.

**Check on the belt.** For $2\to2\to1$ the same calculation gives $(2+1)2+(2+1)1=6+3=9$. Count the arrows in the network diagram. Four input weights plus two output weights give six. Add the three biases, including the two that happen to equal zero. We will train exactly nine numbers.

<!-- page -->

### Example 6 · Hard — The entire first gradient step

We will train the binary MLP on all four XOR rows at once. To make the arithmetic visible, choose simple starting values. The hidden columns already favor different sensors. The output initially ignores both features. This is a chosen starting point, with no claim about the success rate of random starts.

$$
W=\begin{bmatrix}1&-1\\-1/2&1\end{bmatrix},
\quad c=(-1/4,-1/4),\quad v=(0,0),\quad b=0.
$$

**Step 1. Produce the hidden table.** The columns give $a_1=x_1-x_2/2-1/4$ and $a_2=-x_1+x_2-1/4$. Clip negative entries to zero.

| Row | $a_1$ | $a_2$ | $h$ | $y$ |
|:--:|:--|:--|:--|--:|
| 00 | $0-0-1/4=-1/4$ | $0+0-1/4=-1/4$ | $(0,0)$ | 0 |
| 01 | $0-1/2-1/4=-3/4$ | $0+1-1/4=3/4$ | $(0,3/4)$ | 1 |
| 10 | $1-0-1/4=3/4$ | $-1+0-1/4=-5/4$ | $(3/4,0)$ | 1 |
| 11 | $1-1/2-1/4=1/4$ | $-1+1-1/4=-1/4$ | $(1/4,0)$ | 0 |

**Step 2. Compute probabilities, losses and score derivatives.** Each score is $h_1(0)+h_2(0)+0=0$, so each probability is $1/(1+e^0)=1/2$. Each row costs $-\ln(1/2)=\ln2$. The mean is $4\ln2/4=\ln2\approx0.693147$.

For a quiet row the derivative is $(1/2-0)/4=1/8$. For an alert it is $(1/2-1)/4=-1/8$. In visit order,

$$
g=(1/8,-1/8,-1/8,1/8).
$$

Every score ties, so all predictions are 1. The two alert rows are correct. Our starting accuracy is $2/4$.

<!-- page -->

### Example 6 continued · Which weights move first?

**Step 3. Add the contributions to each output parameter.** The bias derivative is $1/8-1/8-1/8+1/8=0$. Use the hidden columns for the two weight derivatives.

$$
\begin{aligned}
\frac{\partial L}{\partial v_1}
 &=\tfrac18(0)-\tfrac18(0)-\tfrac18(\tfrac34)+\tfrac18(\tfrac14)\\
 &=-\tfrac3{32}+\tfrac1{32}=-\tfrac1{16},\\
\frac{\partial L}{\partial v_2}
 &=\tfrac18(0)-\tfrac18(\tfrac34)-\tfrac18(0)+\tfrac18(0)
 =-\tfrac3{32}.
\end{aligned}
$$

**Step 4. Trace the incoming weights.** Both old output weights are zero. Every entry $G_{ir}=g_i(0)D_{ir}$ is zero. Hence every column sum of $G$ and every entry of $X^\top G$ is zero. This accounts for all four entries of $W$ and both entries of $c$.

**Step 5. Take a step of size $1/2$.** Only two parameters change.

$$
v_1^+=0-\tfrac12(-\tfrac1{16})=\tfrac1{32},\qquad
v_2^+=0-\tfrac12(-\tfrac3{32})=\tfrac3{64}.
$$

**Step 6. Check the new scores.** The hidden table is unchanged. Row 00 still scores zero. Row 01 scores $(3/4)(3/64)=9/256$. Row 10 scores $(3/4)(1/32)=3/128$. Row 11 scores $(1/4)(1/32)=1/128$. All four predictions are still 1.

For a positive row $\ln(1+e^s)-s=\ln((1+e^s)/e^s)=\ln(1+e^{-s})$. Use that form on the two middle rows. The new loss is

$$
\begin{aligned}
L^+&=\tfrac14\left[\ln 2+\ln(1+e^{-9/256})
+\ln(1+e^{-3/128})+\ln(1+e^{1/128})\right]\\
&\approx(0.693147+0.675724+0.681497+0.697061)/4
\approx0.686857.
\end{aligned}
$$

The two useful score increases outweigh the cost of raising the last score. On the next step the now nonzero $v$ lets the hidden layer start learning.

<!-- page -->

## 7. Python · Build, train and check both models

### 7.1 NumPy from scratch · One correction at a time

Run the blocks in order in one notebook. All examples run on a CPU. You need NumPy and PyTorch, with no downloads of training data. We use the entire truth table to study which functions a model can fit. Testing on unseen readings is a separate experiment in Section 10.

A row of `X` records two readings. A matching position in a one-dimensional label array gives its answer. The `@` operator performs matrix multiplication, or a dot product for two vectors.

```python
import numpy as np

X = np.array([[0., 0.], [0., 1.],
              [1., 0.], [1., 1.]])
both = np.array([0., 0., 0., 1.])
y = np.array([0., 1., 1., 0.])

def check_rows(X, y):
    if X.ndim != 2 or min(X.shape) == 0:
        raise ValueError("Need a nonempty feature matrix")
    if not np.isfinite(X).all():
        raise ValueError("Use finite readings")
    if y.shape != (len(X),) or not np.isin(y, [0, 1]).all():
        raise ValueError("Use one binary label per row")

def learn(X, y, limit=12, rate=1.):
    check_rows(X, y)
    if limit < 1 or not np.isfinite(rate) or rate <= 0:
        raise ValueError("Check pass limit and learning rate")
    w, b = np.zeros(X.shape[1]), 0.
    history = []
    for _ in range(limit):
        mistakes = 0
        for x, label in zip(X, y):
            error = label - int(x @ w + b >= 0)
            w += rate * error * x
            b += rate * error
            mistakes += int(error != 0)
        history.append((mistakes, w.copy(), b))
        if mistakes == 0:
            break
    return history
```

Use a positive integer pass limit. `zip` pairs a row with its label. `w.copy()` stores a snapshot. Without a copy, later in-place changes to `w` could rewrite the history you intended to inspect.

<!-- page -->

### 7.2 NumPy · Reproduce the two traces

At the end of each epoch count correct decisions with that epoch’s frozen parameters. The Boolean array returned by `>= 0` uses true for 1 and false for 0. `np.count_nonzero` counts true entries in the equality test.

```python
and_run = learn(X, both)
xor_run = learn(X, y, limit=5)
for name, target, run in [("AND", both, and_run),
                          ("XOR", y, xor_run)]:
    print(name, "pass errors  w1  w2   b  correct")
    for t, (errors, w, b) in enumerate(run, 1):
        pred = (X @ w + b >= 0)
        hits = np.count_nonzero(pred == target)
        print(f"{t:8} {errors:6} {w[0]:3.0f} {w[1]:3.0f}"
              f" {b:3.0f} {hits:8}")

assert sum(row[0] for row in and_run) == 11
assert [row[0] for row in xor_run] == [3, 3, 4, 4, 4]
```

Expected output

```text
AND pass errors  w1  w2   b  correct
       1      2   1   1   0        1
       2      3   2   1  -1        2
       3      3   2   1  -2        3
       4      2   2   2  -2        2
       5      1   2   1  -3        4
       6      0   2   1  -3        4
XOR pass errors  w1  w2   b  correct
       1      3  -1   0  -1        2
       2      3  -1   0   0        2
       3      4  -1   0   0        2
       4      4  -1   0   0        2
       5      4  -1   0   0        2
```

The fifth AND pass finishes with four correct decisions. The sixth establishes that an entire pass can leave those parameters unchanged. In the XOR run, the last three passes have four online mistakes each, even though two final decisions per pass are correct.

**A quick experiment.** Try `rate=0.5` with both runs. From zero initialization in exact arithmetic, halving the learning rate halves the first correction. If we halve every parameter, all scores halve, all signs and ties stay the same and the next correction is also halved. Repeating that reasoning shows why the new rate cannot break the XOR cycle.

<!-- page -->

### 7.3 NumPy · Give the network an exact solution

Store the parameters in the order $(W,c,v,b)$. We use matrices with one example per row and one-dimensional arrays for $c$ and $v$. The scalar $b$ broadcasts over all rows. `np.maximum` takes the larger of each entry and zero.

```python
def forward(X, params):
    W, c, v, b = params
    if W.ndim != 2 or W.shape[0] != X.shape[1]:
        raise ValueError("Check input width")
    if (W.shape[1] == 0 or c.shape != (W.shape[1],)
            or v.shape != c.shape or np.ndim(b) != 0):
        raise ValueError("Check hidden and output shapes")
    A = X @ W + c
    U = np.maximum(A, 0.)
    return A, U, U @ v + b

gap = (np.array([[1., -1.], [-1., 1.]]),
       np.zeros(2), np.ones(2), -0.5)

A, U, s = forward(X, gap)
print("  x1   x2   a1   a2   h1   h2    s  out")
for row in np.column_stack((X, A, U, s, s >= 0)):
    print(" ".join(f"{z:4.1f}" for z in row))
np.testing.assert_array_equal(s >= 0, y)
```

Expected output

```text
  x1   x2   a1   a2   h1   h2    s  out
 0.0  0.0  0.0  0.0  0.0  0.0 -0.5  0.0
 0.0  1.0 -1.0  1.0  0.0  1.0  0.5  1.0
 1.0  0.0  1.0 -1.0  1.0  0.0  0.5  1.0
 1.0  1.0  0.0  0.0  0.0  0.0 -0.5  0.0
```

Notice where information is lost. The raw rows $00$ and $11$ differ, yet even the first two differences agree. The output layer can answer the XOR question with these features.

The matrix in `gap` equals its transpose. A program with an accidental transpose could pass this test. The next experiment deliberately uses a matrix whose two off-diagonal entries differ.

<!-- page -->

### 7.4 NumPy · Compute the mean cost and its four gradients

To evaluate BCE without overflowing an exponential, recall that a negative row costs $\ln(1+e^s)$ and a positive row costs $\ln(1+e^{-s})$. The expression $(1-2y)s$ selects $s$ or $-s$ respectively. `np.logaddexp(a, b)` computes $\ln(e^a+e^b)$ with numerical safeguards. Setting its first argument to 0 gives the 1 we need.

For the sigmoid, $\ln p=s-\ln(1+e^s)=-\ln(1+e^{-s})$ because dividing $1+e^s$ by $e^s$ gives $1+e^{-s}$. Exponentiating this nonpositive log probability is safe even for large score magnitudes.

```python
def objective(X, y, params):
    check_rows(X, y)
    W, c, v, b = params
    A, U, s = forward(X, params)
    losses = np.logaddexp(0., (1.0 - 2.0*y) * s)
    p = np.exp(-np.logaddexp(0., -s))
    g = (p - y) / len(X)
    G = g[:, None] * v * (A > 0)
    grads = (X.T @ G, G.sum(axis=0), U.T @ g, g.sum())
    return losses.mean(), s, grads

def move(params, grads, rate):
    return tuple(p - rate*d for p, d in zip(params, grads))
```

With four rows and two hidden units, `g` has shape `(4,)`. The slice `g[:, None]` adds a column dimension, giving `(4, 1)`. Multiplying by the two entries of `v` produces a $4\times2$ array whose entry $(i,r)$ is $g_i v_r$. The mask removes contributions from inactive units.

The sum with `axis=0` adds the rows and leaves one entry per hidden column. In `move` we create new parameters together. The old tuple remains available for comparison.

Use finite, moderate real values in floating-point arrays for inputs and parameters, floating-point binary labels, and a scalar output bias. These short routines assume numerical products fit in memory and in the chosen number format.

<!-- page -->

### 7.5 NumPy · Test the first step before running a loop

Use the deliberately chosen starting values from Example 6. A **checkpoint** here is a snapshot after a specified number of updates. Checkpoint 0 precedes every update.

```python
start = (np.array([[1., -1.], [-.5, 1.]]),
         np.array([-.25, -.25]), np.zeros(2), 0.)
rate = .5
loss0, s0, grad0 = objective(X, y, start)
after = move(start, grad0, rate)
loss1, s1, grad1 = objective(X, y, after)

print(f"mean cost {loss0:.6f} -> {loss1:.6f}")
print("output weight derivatives", grad0[2])
print("scores after step 1", s1)
print("first change in hidden weights")
print((move(after, grad1, rate)[0] - start[0]).round(6))

np.testing.assert_array_equal(after[0], start[0])
np.testing.assert_array_equal(after[1], start[1])
np.testing.assert_allclose(after[2], [1/32, 3/64])
np.testing.assert_allclose(s1, [0., 9/256, 3/128, 1/128])
assert after[3] == 0. and loss1 < loss0
assert (s0 >= 0).all() and (s1 >= 0).all()
```

Expected output

```text
mean cost 0.693147 -> 0.686857
output weight derivatives [-0.0625  -0.09375]
scores after step 1 [0.         0.03515625 0.0234375  0.0078125 ]
first change in hidden weights
[[-3.100e-05  0.000e+00]
 [-1.961e-03  2.878e-03]]
```

The last matrix is the change by the end of **step 2**. Step 1 changed only the output weights. For the top right entry, hidden unit 2 is active only on row 01, where the first feature is zero. Its derivative with respect to the weight from the first input is therefore zero on that second step too.

If a calculation changes hidden weights at the first step, inspect which version of `v` it used. If it returns a zero derivative for both output weights, inspect the hidden table and the reduction over rows.

<!-- page -->

### 7.6 NumPy · Compare all nine derivatives with small nudges

Use the parameters after one update so that the output weights can transmit a signal. For any scalar parameter $q$, keep the other eight fixed. The **central difference** estimates the slope from values equally far to the left and right.

$$
\frac{L(q+\epsilon)-L(q-\epsilon)}{(q+\epsilon)-(q-\epsilon)}
=\frac{L(q+\epsilon)-L(q-\epsilon)}{2\epsilon}.
$$

At this checkpoint all hidden inputs are at least $1/4$ away from zero. Changing one input weight or bias by $10^{-5}$ cannot switch a ReLU branch on our binary rows. This makes it a useful location for a derivative check.

```python
def differences(X, y, params, eps=1e-5):
    estimates = []
    for group, value in enumerate(params):
        result = np.zeros_like(value, dtype=float)
        for index in np.ndindex(result.shape):
            costs = []
            for change in (eps, -eps):
                trial = [np.array(p, dtype=float)
                         for p in params]
                trial[group][index] += change
                costs.append(objective(X, y, trial)[0])
            result[index] = (costs[0] - costs[1]) / (2*eps)
        estimates.append(result)
    return estimates

numeric = differences(X, y, after)
for exact, estimate in zip(grad1, numeric):
    np.testing.assert_allclose(exact, estimate,
                               rtol=0., atol=1e-8)
print(sum(a.size for a in numeric), "derivatives passed")
```

Expected output

```text
9 derivatives passed
```

`np.ndindex` visits each position of an array. For a scalar it yields the empty index `()` once. The two evaluations for each position use copies. Our tolerance allows an absolute difference of $10^{-8}$ per entry for rounding and approximation. This is a local check. It cannot rule out an error that happens only on other inputs.

<!-- page -->

### 7.7 NumPy · Train all the parameters together

Use **full-batch gradient descent**, which computes a mean gradient using all four rows before each update. Keep 101 records for 100 updates so the initial state and the final state are both available.

```python
def train_np(X, y, params, steps, rate):
    records = []
    for step in range(steps + 1):
        loss, scores, grads = objective(X, y, params)
        records.append((params, loss, scores, grads))
        if step < steps:
            params = move(params, grads, rate)
    return records

run = train_np(X, y, start, 100, rate)
print("step    loss     decisions")
for step in [0, 1, 2, 10, 20, 50, 100]:
    _, loss, s, _ = run[step]
    print(f"{step:4}  {loss:.6f}  {(s >= 0).astype(int)}")

learned, final_loss, final_s, _ = run[-1]
print("scores", final_s.round(3))
print("input weights")
print(learned[0].round(3))
np.testing.assert_array_equal(final_s >= 0, y)
```

Expected output

```text
step    loss     decisions
   0  0.693147  [1 1 1 1]
   1  0.686857  [1 1 1 1]
   2  0.680697  [0 1 1 1]
  10  0.618975  [0 1 1 0]
  20  0.518009  [0 1 1 0]
  50  0.212165  [0 1 1 0]
 100  0.068286  [0 1 1 0]
scores [-2.224  3.42   3.321 -2.224]
input weights
[[ 2.089 -2.141]
 [-2.085  2.148]]
```

Read the learned matrix by columns. The first column places a positive weight on the left and a nearly opposite weight on the right. The second reverses those roles. The training procedure has adjusted the approximate difference detectors we supplied at the start.

At steps 10 and 100 the decisions agree but the cost continues to change. A loss of zero would require the correct label to have probability exactly 1 on every row. The sigmoid of any finite real score lies strictly between 0 and 1 in exact arithmetic.

<!-- page -->

### 7.8 PyTorch · Recreate the perceptron updates

A PyTorch **tensor** is an array that can also participate in automatic differentiation, the library’s calculation of derivatives through recorded operations. First use tensors for ordinary arithmetic. The mistake rule already tells us what to change.

Use 64-bit floating point on the CPU to match NumPy’s precision. `torch.as_tensor` converts the arrays. It may share storage with them, so we leave the input data unchanged. `.item()` reads one scalar value.

```python
import torch
from torch import nn

dtype = torch.float64
def tensor(a):
    return torch.as_tensor(a, dtype=dtype, device="cpu")

Xt, yt = tensor(X), tensor(y)

def learn_torch(X, y, limit, rate=1.):
    w = X.new_zeros(X.shape[1])
    b = X.new_zeros(())
    history = []
    for _ in range(limit):
        errors = 0
        for x, label in zip(X, y):
            pred = (x @ w + b >= 0).to(X.dtype)
            error = label - pred
            w += rate * error * x
            b += rate * error
            errors += int(error.item() != 0)
        history.append((errors, w.clone(), b.item()))
        if not errors:
            break
    return history

for target, expected in [(both, and_run), (y, xor_run)]:
    found = learn_torch(Xt, tensor(target), len(expected))
    assert len(found) == len(expected)
    for (a, w, b), (e, u, c) in zip(found, expected):
        assert a == e and b == c
        np.testing.assert_array_equal(w.numpy(), u)
print("Both perceptron histories agree.")
```

Expected output

```text
Both perceptron histories agree.
```

`new_zeros` inherits the input’s device and number format. `clone` serves the same purpose here as the earlier NumPy copy. We checked the weights, bias and mistake count after every pass.

<!-- page -->

### 7.9 PyTorch · Translate columns into rows

A PyTorch **module** groups a computation and its parameters. `nn.Sequential` feeds the output of one module into the next. `nn.Linear(d, k)` implements an affine map. It stores one weight **row** per output unit and multiplies by the transpose of that stored matrix. To get $XW+c$, store $W^\top$ because $(W^\top)^\top=W$.

```python
def model_from(params):
    W, c, v, b = params
    d, k = W.shape
    net = nn.Sequential(
        nn.Linear(d, k, dtype=dtype),
        nn.ReLU(),
        nn.Linear(k, 1, dtype=dtype)
    )
    with torch.no_grad():
        net[0].weight.copy_(tensor(W.T))
        net[0].bias.copy_(tensor(c))
        net[2].weight.copy_(tensor(v[None, :]))
        net[2].bias.copy_(tensor(b).reshape(1))
    return net

net = model_from(start)
with torch.no_grad():
    pre = net[0](Xt)
    hidden = net[1](pre)
    scores = net[2](hidden).squeeze(-1)
    solved = model_from(gap)(Xt).squeeze(-1)
print(sum(p.numel() for p in net.parameters()), "parameters")
print(hidden.numpy())
print("constructed scores", solved.numpy())
np.testing.assert_allclose(pre.numpy(), forward(X, start)[0])
np.testing.assert_allclose(scores.numpy(), s0)
np.testing.assert_allclose(solved.numpy(), forward(X, gap)[2])
```

Expected output

```text
9 parameters
[[0.   0.  ]
 [0.   0.75]
 [0.75 0.  ]
 [0.25 0.  ]]
constructed scores [-0.5  0.5  0.5 -0.5]
```

`torch.no_grad()` skips recording operations when loading values or inspecting predictions. `copy_` replaces the layer’s initial random entries. The last layer returns shape `(n, 1)`. Calling `squeeze(-1)` removes just that last dimension, preserving the batch even for one row.

<!-- page -->

### 7.10 PyTorch · Compare the entire learning process

An **optimizer** applies a parameter update. PyTorch’s `SGD` implements stochastic gradient descent, usually using randomly selected rows or groups. Here we supply all four rows every time. With its default zero momentum and zero weight decay, the step is exactly our subtraction of the learning rate times the gradient. No past updates or extra penalties enter the formula.

Use `BCEWithLogitsLoss`, which accepts raw scores and averages over entries by default. The call to `backward` computes gradients, which PyTorch stores in `.grad`. Clear old gradients before each pass. The function below reverses the layout conversion for either the parameters or their gradients.

```python
def read_net(net, gradients=False):
    def array(param):
        item = param.grad if gradients else param
        return item.detach().numpy().copy()
    return (array(net[0].weight).T, array(net[0].bias),
            array(net[2].weight)[0], array(net[2].bias)[0])

def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-10)

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(net.parameters(), lr=rate)

for step, (params, cost, scores, grad) in enumerate(run):
    optimizer.zero_grad(set_to_none=True)
    out = net(Xt).squeeze(-1)
    loss = loss_fn(out, yt)
    loss.backward()
    close(out.detach().numpy(), scores)
    close(loss.item(), cost)
    for a, b in zip(read_net(net), params):
        close(a, b)
    for a, b in zip(read_net(net, gradients=True), grad):
        close(a, b)
    if step < len(run) - 1:
        optimizer.step()
print(len(run), "checkpoints agree")
```

Expected output

```text
101 checkpoints agree
```

`detach` returns a tensor outside the derivative calculation. We compared scores, mean cost, every parameter and every derivative, including the final state. The last iteration checks the result without taking a 101st update.

<!-- page -->

### 7.11 PyTorch · A failure worth reproducing

Can the same architecture fail with a different start? Set $W$ to the identity matrix, with ones on the diagonal and zeros elsewhere. It copies both inputs. Give both hidden units a bias of 1. Initialize both output weights and the output bias at zero. All hidden inputs are positive. No ReLU is stuck at zero.

```python
flat = (np.eye(2), np.ones(2), np.zeros(2), 0.)
still = model_from(flat)
opt = torch.optim.SGD(still.parameters(), lr=rate)
for _ in range(10):
    opt.zero_grad(set_to_none=True)
    scores = still(Xt).squeeze(-1)
    cost = loss_fn(scores, yt)
    cost.backward()
    opt.step()

with torch.no_grad():
    scores = still(Xt).squeeze(-1)
    print("scores", scores.numpy())
    print(f"loss {loss_fn(scores, yt).item():.6f}")
for p, q in zip(read_net(still), flat):
    close(p, q)
for grad in read_net(still, gradients=True):
    close(grad, np.zeros_like(grad))
```

Expected output

```text
scores [0. 0. 0. 0.]
loss 0.693147
```

The positive and negative rows cancel in each output derivative. The zero output weights block any gradient to the hidden parameters. Exercise 7 asks you to verify the cancellation and design an extra feature that breaks it.

A **stationary point** is a differentiable parameter setting at which every first derivative is zero. This one has cost $\ln2$. The earlier run found parameters with lower cost, so this stationary point cannot be a global minimum, a point with the smallest cost over all possible parameters.

Here we have two kinds of failure on the same truth table. The perceptron lacks a separating line in the input plane. The MLP has enough units to solve the problem, yet this particular training run makes no progress. Knowing which case you face changes the next experiment to run.

<!-- page -->

## 8. Common mistakes

### 8.1 When the decisions look wrong

**Changing the tie rule mid-calculation.** The learned AND state $(2,1,-3)$ puts $11$ exactly on the boundary. With `>= 0` it predicts 1. With `> 0` it predicts 0. Changing one character in the prediction code can change the entire training trace. Write down $H(0)$ before working with zeros.

**Dropping the bias.** With our convention, any perceptron with no bias predicts 1 on the zero vector, regardless of its weights. It therefore fails even the first row of AND. Check whether a row of all zeros can receive the required decision before spending time tuning weights.

**Calling the boundary itself a probability.** The score $s=2$ is a legitimate real number. A probability of 2 is impossible. To obtain a model probability use $\sigma(2)=1/(1+e^{-2})\approx0.881$. A confident score alone gives no guarantee that 88.1 percent of comparable examples in the world will be positive.

**Adding layers and omitting the activation.** Two successive `nn.Linear` modules implement an affine map. Check the list of modules and print the hidden values before and after the activation. If every ReLU is operating on the same side of zero throughout the region you care about, each is either an identity or a constant there. On that region the resulting score is affine.

**Blaming the data when two hidden rows coincide.** Suppose two inputs with opposite labels both give the same $h$. For every choice of $v,b$ their scores equal the same number $h\cdot v+b$. Changing only the final layer cannot separate them. Inspect earlier features. An identical hidden pair is safe for equal labels, as $00$ and $11$ show for XOR.

**Using accuracy as proof of generalization.** Four correct answers exhaust the binary truth table. They give no measurement of accuracy on analog readings, new sensors or real parcels. Write down the domain of the claim next to the reported result.

<!-- page -->

### 8.2 When the training loop looks wrong

**Comparing different parameter layouts.** For a two-by-two weight matrix, the wrong transpose still fits. Use different input and hidden widths in a test or use a nonsymmetric matrix with a hand-computed row. Check $A$ before checking the final decision.

**Mixing a column of scores with a vector of labels.** NumPy subtraction between shapes `(4, 1)` and `(4,)` can produce a $4\times4$ grid of all pairwise differences. You want four corresponding differences. Inspect shapes and require `scores.shape == y.shape` before forming residuals. With one output per row, `squeeze(-1)` safely removes the last size-one dimension.

**Applying sigmoid twice.** `BCEWithLogitsLoss` expects a raw score. If $s=0$, the model probability is $1/2$. Feeding $1/2$ as a new score instead produces $\sigma(1/2)\approx0.622$. That is a different objective with a different derivative.

**Averaging twice or accumulating by accident.** A factor of exactly four between the two implementations suggests a sum versus a mean on our four rows. If the first step agrees and the second fails, check that stored gradients were cleared. Gradients from repeated PyTorch backward calls add together unless you clear them.

**Testing the derivative at a corner.** For ReLU at zero a central difference gives $[R(\epsilon)-R(-\epsilon)]/(2\epsilon)=(\epsilon-0)/(2\epsilon)=1/2$ for $\epsilon>0$. The two one-sided slopes are 1 and 0. The numerical answer is their average, while the chosen backward multiplier is 0. Test away from the corner to check the differentiable calculation.

**Diagnosing every stall as an inactive unit.** A unit may output a positive number on every row and still receive zero total gradient. Check the per-row contributions before summing them. Section 7.11 gives one case in which positive and negative terms cancel precisely.

> **A practical order of checks.** Check a single row, then all hidden values, then the scores and cost, then one update. Run a long loop only after those comparisons agree.

<!-- page -->

## 9. Ten exercises

Use $H(s)=1$ when $s\ge0$ and $H(s)=0$ otherwise. Write $R(t)=\max(0,t)$ for ReLU. A perceptron predicts $\hat y=H(w\cdot x+b)$. In the MLP, the input is a row, $h=R(xW+c)$ and the output score is $s=h\cdot v+b$. Apply $R$ separately to each entry.

The [full solutions](#solutions-to-the-ten-exercises) follow the mini project.

### Easy · Predict and check

**1. The dispatch rule.** A parcel has two binary flags. The first means urgent. The second means held for inspection. Dispatch now if and only if the parcel is urgent and clear of inspection. The weights are $w=(2,-3)$.

Compute all four scores and decisions for $b=-1$. Find every real bias that implements this rule with those weights. Explain what happens at each endpoint of your range.

**2. The last correction.** Start with $w=(0,0)$, $b=0$ and learning rate $\eta=1/2$. For each row in the order shown, add $\eta(y-\hat y)x$ to $w$ and $\eta(y-\hat y)$ to $b$.

| Row | Input $x$ | Label $y$ |
|:--|:--|--:|
| A | $(0,0)$ | 0 |
| B | $(1,0)$ | 1 |
| C | $(1,1)$ | 0 |

Record the score, prediction and updated parameters at each visit. Evaluate the final parameters on all three rows. Did any earlier success disappear?

**3. Two orders at once.** Each row of $X$ is a different order. Compute the hidden inputs $A=XW+c$, hidden outputs $U=R(A)$, scores and decisions. Add the same $c$ to each row. How many adjustable numbers are in this network, including biases? What changes when you send ten orders together?

$$
\begin{aligned}
X&=\begin{bmatrix}2&1\\0&1\end{bmatrix},\quad
W=\begin{bmatrix}1&-1&2\\0&2&-1\end{bmatrix},\\
c&=(-1,1,0),\quad v=(2,1,-1),\quad b=-1/2.
\end{aligned}
$$

<!-- page -->

### Medium · Trace the effect of a change

**4. A band of acceptable values.** A machine accepts a part when a real measurement $t$ gives $H(s)=1$. It uses $h_1=R(t-1)$, $h_2=R(t-3)$ and $s=h_1-2h_2-1$.

Write the score separately in each region where the same hidden units are positive. Find the entire set of accepted measurements, including any endpoints. Could a single perceptron on $t$ accept exactly this set? Prove your answer.

**5. A repair with side effects.** A perceptron starts with $w=(-1,0)$ and $b=0$. Three examples have inputs $x=(2,-1)$, $u=(-2,0)$ and $z=(1,3)$ with labels $1,1,0$ respectively.

Correct only the mistake on $x$ using the update from Exercise 2. Derive the change in score of any other row $r$. Evaluate all three scores after a step with $\eta=1$. Find all positive learning rates that make all three decisions correct after this one step.

**6. A hidden unit goes quiet.** Take one row $x=(2,-1)$ with $y=0$ and use

$$
W=\begin{bmatrix}1&0\\1&1\end{bmatrix},\quad
c=(0,0),\quad v=(2,-3),\quad b=-2.
$$

For label zero the binary cross-entropy loss is $L=\ln(1+e^s)$. Find every parameter derivative. Take a simultaneous gradient descent step of size $1/4$. Recompute the hidden outputs, decision and loss. If we keep training on this row alone by plain gradient descent, which parameters can still change?

**7. Busy units, motionless weights.** Give equal weight to the four binary inputs $(0,0)$, $(0,1)$, $(1,0)$ and $(1,1)$ with XOR labels $0,1,1,0$. Minimize mean binary cross-entropy. Start with $W$ equal to the two-by-two identity matrix (ones on the diagonal and zeros elsewhere), $c=(1,1)$, $v=(0,0)$ and $b=0$.

Prove that every parameter gradient vanishes even though both hidden outputs are positive on every row. Add a third hidden unit $h_3=R(x_1+x_2-1.5)$ with output weight zero. Compute the derivative for this new weight. Keeping all three hidden units fixed, find output weights and a bias giving four correct decisions.

<!-- page -->

### Hard · Find the limit or build a counterexample

**8. The cheapest error.** A dispatch system must classify four possible inputs. Each mistake incurs the cost in the last column. Correct decisions cost zero.

| Case | Input | Label | Cost of a mistake |
|:--|:--|--:|--:|
| A | $(0,0)$ | 1 | 5 |
| B | $(4,0)$ | 0 | 2 |
| C | $(4,3)$ | 1 | 7 |
| D | $(0,1)$ | 0 | 3 |

Find a point that is both a weighted average of A and C and a weighted average of B and D, with positive weights summing to one in each pair. Use it to prove that no single perceptron can achieve zero total cost. Find the minimum cost and a rule attaining it. Then build a two-unit ReLU hidden layer that permits zero cost.

**9. Identical predictions, different training.** For one real input $t$ take $h=R(wt+c)$ and $s=vh+b$. Starting from any parameters, multiply $w,c$ by a positive number $\lambda$ and divide $v$ by $\lambda$, leaving $b$ alone. Prove that the score stays the same for every $t$.

Take $(w,c,v,b)=(1,0,2,-2)$ and $\lambda=2$. In each version take one simultaneous gradient descent step of size $1/4$ on $t=1$ with label zero and loss $\ln(1+e^s)$. Compare the new scores. Derive how to adjust the learning rates of the rescaled parameters so the two versions still correspond after one step for general $\lambda$. Assume $wt+c\ne0$.

**10. Four switches, then any number.** A panel with $n\ge1$ binary switches has count $k=x_1+\cdots+x_n$. Use hidden units $h_j=R(k-j)$ for $j=0,\ldots,n-1$. Index their output weights from zero, giving $s(k)=b+\sum_{j=0}^{n-1}v_jh_j$.

For any prescribed real scores $a_0,\ldots,a_n$, construct weights and bias with $s(k)=a_k$ for every possible count. Start with $s(k+1)-s(k)$. For $n=4$, require score $+1$ for odd counts and $-1$ for even counts. Compute all parameters and verify the scores. Can any one of these four hidden units be omitted while preserving the five exact scores, using only the remaining units and a bias?

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**One decision.** For an input row $x$, a perceptron predicts $\hat y=H(x\cdot w+b)$. The step $H$ gives 1 for a nonnegative score, including zero. The boundary of a nonconstant perceptron is a line in two dimensions and a hyperplane in higher dimensions.

**One mistake.** Compute $e=y-\hat y$ using the old weights. With learning rate $\eta>0$ update both groups together.

$$
w^+=w+\eta e x,\quad b^+=b+\eta e,\quad
s^+(x)-s(x)=\eta e(\lVert x\rVert^2+1).
$$

A different row $z$ changes score by $\eta e(z\cdot x+1)$. From zero on a finite, strictly separable set the number of mistakes is at most $B^2/\gamma^2$, with maximum extended input length $B$ and positive signed margin $\gamma$ for a unit separator. Include the bias by appending a 1 to every input.

**One impossibility.** For an affine score the sum of the two agreeing-corner scores equals the sum of the two disagreeing-corner scores. XOR requires the former to be negative and the latter nonnegative. No choice of weights can do this.

**One construction.** A hidden layer computes $h=R(xW+c)$, with $R(t)=\max(0,t)$ entry by entry. A final affine score is $s=h\cdot v+b$. Opposite differences give the two hidden features

$$
h_1=R(x_1-x_2),\quad h_2=R(x_2-x_1),\quad
s=h_1+h_2-\tfrac12=|x_1-x_2|-\tfrac12.
$$

This solves XOR with two hidden units. Purely affine layers collapse into a single affine map. A dense layer with $d$ inputs and $k$ outputs has $(d+1)k$ parameters including biases.

**One training step.** For $n$ rows use $A=XW+c$, $U=R(A)$, $\mathbf s=Uv+b$. Mean binary cross-entropy gives $g_i=(\sigma(s_i)-y_i)/n$ and $G_{ir}=g_i v_r\mathbf1[A_{ir}>0]$. The weight gradients are $X^\top G$ and $U^\top g$. The bias gradients sum $G$ and $g$ over rows. Use the same old parameters for every derivative.

**One question to keep asking.** What happens away from the examples that defined the task? A perfect fit at four corners leaves the interior undecided.

<!-- page -->

### Mini project · Can the old light run on new sensors?

The replacement sensors report nine levels from fully clear to fully blocked. Each reading is one of $0,1/8,2/8,\ldots,8/8$. The new specification says a beam counts as blocked when its reading is **at least $1/2$**. The light must turn on exactly when one beam counts as blocked.

The hardware team has two candidate networks. Both passed the four original checks. Your job is to produce an acceptance report with three parts.

1. Confirm the original checks and find a new reading on which the networks disagree.
2. Evaluate every allowed input. Count false alarms and missed alerts separately. Explain the difference in behavior.
3. Build a network that meets the new specification on every allowed reading. Verify the result in NumPy and PyTorch.

This is a small **exhaustive test**, meaning we evaluate every member of the specified input domain. We are checking agreement with an explicit rule on synthetic inputs. No real conveyor data or estimates of future traffic are involved.

### First, make a prediction on paper

The first network uses the gap score $s_{\rm gap}=|x_1-x_2|-1/2$. The second uses the sum score $s_{\rm sum}=1/2-|x_1+x_2-1|$. Both turn the light on for scores of zero or higher.

For $00$ and $11$ the sum equals 0 or 2. Its distance from 1 is 1 either way, giving $1/2-1=-1/2$. For $01$ and $10$ the sum is 1, giving $1/2-0=1/2$. All four scores agree with the gap network.

Before reading the reference implementation, fill in this small table. Count a **false alarm** when the device lights up on a quiet case. Count a **miss** when the device stays quiet on an alert.

| Readings | Required light | Gap decision | Sum decision |
|:--|:--:|:--:|:--:|
| $(1/4,1/4)$ | ? | ? | ? |
| $(3/8,1/2)$ | ? | ? | ? |
| $(1/2,1)$ | ? | ? | ? |

Keep your three predictions. A single correct count across the full grid can hide very different kinds of errors.

<!-- page -->

### Mini project · Build the second MLP

Let $t=x_1+x_2-1$. The identity $|t|=R(t)+R(-t)$ gives the hidden units for the sum network. The first has weights $(1,1)$ and bias $-1$. The second has weights $(-1,-1)$ and bias $1$. To subtract both reports, give each output weight $-1$ and set the output bias to $1/2$.

Continue the notebook from Section 7. First verify the decisions at the corners, then compare both networks on the three additional inputs.

```python
band = (np.array([[1., -1.], [1., -1.]]),
        np.array([-1., 1.]), -np.ones(2), .5)

def required(rows):
    blocked = (rows >= .5)
    return blocked[:, 0] != blocked[:, 1]

def decide(rows, params):
    return forward(rows, params)[2] >= 0

probe = np.array([[1/4, 1/4], [3/8, 1/2], [1/2, 1.]])
for params in (gap, band):
    np.testing.assert_array_equal(decide(X, params), y)
print("required gap sum")
print(np.column_stack((required(probe), decide(probe, gap),
                       decide(probe, band))).astype(int))
```

Expected output

```text
required gap sum
[[0 0 1]
 [1 0 1]
 [0 1 1]]
```

**Read the probes.** At $(1/4,1/4)$ both beams count as clear. The gap is zero but the sum is $1/2$, just enough to give the sum network score zero and a false alarm.

At $(3/8,1/2)$ only the second beam counts as blocked. The gap is $1/8$, too small for an alert from the gap network. The sum is $7/8$, only $1/8$ away from 1. The sum network correctly lights up.

At $(1/2,1)$ both beams count as blocked. The gap is $1/2$ and the sum is $3/2$. Both networks score zero. Both give a false alarm. This last case shows why an inclusive cutoff deserves its own test.

<!-- page -->

### Mini project · Count every failure

There are nine choices for the left reading and nine for the right, giving $9(9)=81$ ordered pairs. The first four levels count as clear and the last five as blocked. There are $4(5)=20$ clear-blocked pairs and $5(4)=20$ blocked-clear pairs. Expect 40 alerts and $81-40=41$ quiet cases.

```python
levels = np.arange(9) / 8
grid = np.array([(a, b) for a in levels for b in levels])
truth = required(grid)
assert grid.shape == (81, 2) and truth.sum() == 40

def report(pred, truth):
    if pred.shape != truth.shape:
        raise ValueError("Need matching decision arrays")
    correct = np.count_nonzero(pred == truth)
    false = np.count_nonzero(pred & ~truth)
    missed = np.count_nonzero(~pred & truth)
    return int(correct), int(false), int(missed)

pg = decide(grid, gap)
ps = decide(grid, band)
pl = decide(grid, learned)
print("model    correct false missed")
for name, pred in [("gap", pg), ("sum", ps),
                   ("trained", pl)]:
    print(f"{name:8}", *report(pred, truth))
print("gap vs sum", np.count_nonzero(pg != ps))
print("gap vs trained", np.count_nonzero(pg != pl))
```

Expected output

```text
model    correct false missed
gap      67 2 12
sum      60 21 0
trained  67 2 12
gap vs sum 31
gap vs trained 0
```

In this block the arrays contain Boolean values. `~` reverses each truth value and `&` requires both conditions at the same position. The three counts in a row must sum to 81. For the gap model $67+2+12=81$. The sum model misses no required alerts, yet $60+21+0=81$ reveals many false alarms.

The trained model from Section 7 gives the same decisions as the gap model on this grid. Between grid points their scores can lead to different decisions. At $(0.45,0)$ the gap score is $0.45-0.5=-0.05$. The trained score is approximately $2.682(2.089(0.45)-0.021)-2.224\approx0.24$, since the second hidden unit is inactive. This extra point is outside the device specification.

<!-- page -->

### Mini project · Explain the patterns without a loop

![All 81 sensor states, with required alerts on the left and the gap and sum network errors in the other panels. The gap makes two false alarms and misses twelve alerts. The sum makes twenty-one false alarms.](figures/ch11-grid.svg)

Multiply the readings by 8 and call the resulting integers $i,j$. Each goes from 0 to 8. A blocked beam has value at least 4.

**Gap.** An alert needs $|i-j|\ge4$. When both readings are low the largest difference is $3-0=3$. When both are high the only pairs with difference 4 are $(4,8)$ and $(8,4)$, the two false alarms. For a low first reading $i=0,1,2,3$, count high second readings $j\ge4$ with $j-i<4$. The possibilities are none, then 4, then 4 and 5, then 4 through 6. That makes $0+1+2+3=6$ misses. Reversing the sensors doubles the count to 12.

**Sum.** The condition $|i+j-8|\le4$ means $4\le i+j\le12$. A mixed pair has sum at least $0+4=4$ and at most $3+8=11$, so no alert is missed. For two low readings, sums 4, 5 and 6 have $3,2,1$ ordered pairs respectively. For two high readings, subtract 4 from each. The two remaining numbers are between 0 and 4 and must sum to at most 4. The five possible sums have $1,2,3,4,5$ ordered pairs. False alarms total $3+2+1+1+2+3+4+5=21$.

Both gap false alarms are also sum false alarms. So $21-2=19$ false alarms belong only to the sum model. Add the 12 gap misses and the models disagree on $19+12=31$ rows.

<!-- page -->

### Mini project · Build a network that checks each sensor first

We know the exact specification. In ordinary software we could deploy `required` directly. The design challenge here is to express the rule using only affine maps, ReLUs and one final decision. Begin by constructing a function of a single reading $t$.

The highest clear value is $3/8$ and the lowest blocked value is $4/8$. Build a ramp rising from zero to one over that gap. Its slope must be the change in height divided by the change in input, $(1-0)/(4/8-3/8)=8$. Use a second ReLU to cancel the slope after $4/8$.

$$
q(t)=8R(t-3/8)-8R(t-4/8).
$$

* For $t\le3/8$ both terms vanish, so $q(t)=0$.
* For $3/8<t<4/8$ only the first term survives. We get $8(t-3/8)=8t-3$. No allowed device reading lies in this open interval.
* For $t\ge4/8$ both arguments are nonnegative. We get $8(t-3/8)-8(t-4/8)=8t-3-8t+4=1$.

On the nine levels $q$ therefore produces the required bit. Compute the two ReLU terms for each sensor in a first hidden layer of width four, giving a row $u$.

$$
u=\big(R(x_1-3/8),R(x_1-4/8),R(x_2-3/8),R(x_2-4/8)\big).
$$

The second hidden layer needs the difference of the two bits and its negative. Subtract the two formulas for $q$.

$$
\begin{aligned}
d&=q(x_1)-q(x_2)=(8u_1-8u_2)-(8u_3-8u_4)\\
 &=8u_1-8u_2-8u_3+8u_4.
\end{aligned}
$$

Use those four coefficients as one column and their negatives as the other. The second hidden layer produces $(R(d),R(-d))$. The old output weights $(1,1)$ and bias $-1/2$ now solve the right problem. The widths are $2\to4\to2\to1$, giving $3(4)+5(2)+3(1)=12+10+3=25$ parameters.

<!-- page -->

### Mini project · Verify the deeper network

Put the two matrices into NumPy. After computing the first hidden table, reuse the same `forward` function with that table as input. The first layer’s repeated columns copy the relevant reading before subtracting the two cutoffs.

```python
W1 = np.array([[1., 1., 0., 0.], [0., 0., 1., 1.]])
c1 = np.array([-3/8, -4/8, -3/8, -4/8])
column = np.array([8., -8., -8., 8.])
W2 = np.column_stack((column, -column))
tail = (W2, np.zeros(2), np.ones(2), -.5)

U1 = np.maximum(grid @ W1 + c1, 0.)
_, U2, fixed = forward(U1, tail)
np.testing.assert_array_equal(fixed >= 0, truth)
print("NumPy", report(fixed >= 0, truth))
```

Expected output

```text
NumPy (81, 0, 0)
```

For PyTorch, prepend a dense layer and a ReLU to the two-layer model returned by `model_from`. Use the same weights and compare **every score** with NumPy.

```python
first = nn.Linear(2, 4, dtype=dtype)
deep = nn.Sequential(first, nn.ReLU(), model_from(tail))
with torch.no_grad():
    first.weight.copy_(tensor(W1.T))
    first.bias.copy_(tensor(c1))
    actual = deep(tensor(grid)).squeeze(-1).numpy()
np.testing.assert_array_equal(actual, fixed)
print("PyTorch", report(actual >= 0, truth))
print("parameters", sum(p.numel() for p in deep.parameters()))
```

Expected output

```text
PyTorch (81, 0, 0)
parameters 25
```

**Acceptance report.** The two original designs passed all four binary checks but disagreed on 31 of the 81 allowed pairs. The deeper network passed all 81. Its first layer lets the next layer compare the specified blocked states. The construction depends on the gap between adjacent device levels. If the device later reports every real reading, $(0.49,0)$ would produce $q(0.49)=8(0.49)-3=0.92$, causing a false alarm. Keep the nine-level assumption with the result.

<!-- page -->

## Solutions to the ten exercises

### 1. The dispatch rule

Only $(1,0)$ means urgent and clear. Substitute the two flags in $s=2x_1-3x_2+b$. For the desired label 1 we need $s\ge0$. For label 0 we need $s<0$.

| Flags | Score | At $b=-1$ | Decision | Required condition |
|:--|:--|--:|--:|:--|
| $(0,0)$ | $b$ | $-1$ | 0 | $b<0$ |
| $(0,1)$ | $-3+b$ | $-4$ | 0 | $b<3$ |
| $(1,0)$ | $2+b$ | $1$ | 1 | $b\ge-2$ |
| $(1,1)$ | $2-3+b=b-1$ | $-2$ | 0 | $b<1$ |

The tightest upper limit is $b<0$. It also guarantees $b<1$ and $b<3$. Combining it with the lower limit gives $-2\le b<0$. At $b=-2$ the urgent, clear parcel scores exactly zero and goes out. At $b=0$ the ordinary, clear parcel also scores zero. Dispatching that parcel violates the rule.

### 2. The last correction

Call the signed change to the bias $q=(y-\hat y)/2$. The change to the weights is $qx$. At each visit use the parameters left by the preceding row.

| Row | Score before update | $\hat y$ | $q$ | New $w$ | New $b$ |
|:--|:--|--:|--:|:--|--:|
| A | $0+0=0$ | 1 | $-1/2$ | $(0,0)$ | $-1/2$ |
| B | $0-1/2=-1/2$ | 0 | $1/2$ | $(1/2,0)$ | $0$ |
| C | $1/2+0=1/2$ | 1 | $-1/2$ | $(0,-1/2)$ | $-1/2$ |

A has zero input, so the update changes only the shared bias. B adds $(1/2,0)$ to the weights. C adds $(-1/2,-1/2)$, canceling the first weight.

With the final parameters the score is $-x_2/2-1/2$. A and B each score $-1/2$ and C scores $-1$. All predictions are zero. Immediately after the B update its score was $1/2+0=1/2$, correctly giving 1. C’s correction undid that success. To check for convergence, make a complete pass with no mistakes.

<!-- page -->

### 3. Two orders at once

The first row of $X$ selects twice the first row of $W$ plus the second. The second row of $X$ selects only the second row of $W$. Multiply first, then add each of the three biases down its column.

$$
\begin{aligned}
XW
&=\begin{bmatrix}2(1)+0&2(-1)+2&2(2)-1\\0+0&0+2&0-1\end{bmatrix}
=\begin{bmatrix}2&0&3\\0&2&-1\end{bmatrix},\\
A
&=\begin{bmatrix}2-1&0+1&3+0\\0-1&2+1&-1+0\end{bmatrix}
=\begin{bmatrix}1&1&3\\-1&3&-1\end{bmatrix},\\
U&=\begin{bmatrix}1&1&3\\0&3&0\end{bmatrix}.
\end{aligned}
$$

ReLU keeps the three positive entries of the first row. It replaces the two negative entries of the second row by zero. Take each new row’s dot product with $v$ and add $b$.

$$
\begin{aligned}
s_1&=1(2)+1(1)+3(-1)-1/2=2+1-3-1/2=-1/2,\\
s_2&=0(2)+3(1)+0(-1)-1/2=3-1/2=5/2.
\end{aligned}
$$

The first order gets decision 0 and the second gets decision 1.

**Count what can change during training.** For each of three hidden units, we can tune two incoming weights and one bias. For the output, we can tune three weights and one bias.

| Parameter | Number of entries |
|:--|--:|
| $W$ | $2\cdot3=6$ |
| $c$ | 3 |
| $v$ | 3 |
| $b$ | 1 |

The total is $6+3+3+1=13$. With ten orders, $X$ has shape $10\times2$, both $A$ and $U$ have shape $10\times3$, and there are ten scores. Every row uses the same 13 parameters. Increasing the number of orders increases the number of intermediate values we compute and store.

<!-- page -->

### 4. A band of acceptable values

The first unit turns positive when $t>1$. The second turns positive when $t>3$. These two values divide the number line into three regions. At the exact point where a unit begins to rise its output is zero.

| Region | $h_1$ | $h_2$ | $s=h_1-2h_2-1$ |
|:--|:--|:--|:--|
| $t\le1$ | 0 | 0 | $-1$ |
| $1<t\le3$ | $t-1$ | 0 | $(t-1)-1=t-2$ |
| $t>3$ | $t-1$ | $t-3$ | $t-1-2t+6-1=4-t$ |

Check which parts of these regions have $s\ge0$.

- In the first region $-1<0$ throughout. No value passes.
- In the second region $t-2\ge0$ requires $t\ge2$. Combining this with $1<t\le3$ gives $2\le t\le3$.
- In the third region $4-t\ge0$ requires $t\le4$. Combining this with $t>3$ gives $3<t\le4$.

Together these give the closed interval $[2,4]$. At $t=2$ the score is $2-2=0$. At $t=4$ it is $4-4=0$. Both endpoints pass. At $t=3$ the score reaches $3-2=1$. Each additional unit of $t$ now raises $h_1$ by one and raises the penalty $2h_2$ by two. The net slope changes from $+1$ to $-1$.

**Why one perceptron fails.** A single unit accepts exactly when $wt+b\ge0$ for some numbers $w,b$. Subtract $b$ from both sides to get $wt\ge-b$.

- For $w>0$, division gives $t\ge-b/w$. Arbitrarily large values pass.
- For $w<0$, division reverses the inequality, giving $t\le-b/w$. Arbitrarily small values pass.
- For $w=0$, the test is $b\ge0$, independent of $t$. Either every value passes or none passes.

These cases cover every real weight. The desired set is nonempty and bounded on both sides. No case gives that set.

<!-- page -->

### 5. A repair with side effects

Write $s(r)$ for the original score of a row $r$ and $s'(r)$ for its score after the correction. Initially $s(r)=-r_1$. Thus $s(x)=-2$, $s(u)=2$ and $s(z)=-1$. Only $x$ is wrong. Its label minus prediction is $1-0=1$.

The new parameters are $w'=w+\eta x$ and $b'=b+\eta$. Substitute both into the score for a general row.

$$
\begin{aligned}
s'(r)&=(w+\eta x)\cdot r+(b+\eta)\\
&=w\cdot r+b+\eta(x\cdot r)+\eta\\
&=s(r)+\eta(x\cdot r+1),\\
s'(r)-s(r)&=\eta(x\cdot r+1).
\end{aligned}
$$

The extra 1 comes from updating the bias. The dot product alone would miss that contribution. Compute the coefficient of $\eta$ separately for each row.

| Row $r$ | $x\cdot r+1$ | New score | At $\eta=1$ |
|:--|:--|:--|--:|
| $x$ | $2(2)+(-1)(-1)+1=6$ | $-2+6\eta$ | 4 |
| $u$ | $2(-2)+(-1)(0)+1=-3$ | $2-3\eta$ | $-1$ |
| $z$ | $2(1)+(-1)(3)+1=0$ | $-1$ | $-1$ |

At rate 1 the mistake moves from $x$ to $u$. For $z$ the weight change lowers the score by exactly the amount the bias raises it.

**Choose the rate.** Both $x$ and $u$ need nonnegative scores. Separate the two requirements.

$$
\begin{aligned}
-2+6\eta\ge0&\iff 6\eta\ge2\iff \eta\ge1/3,\\
2-3\eta\ge0&\iff 2\ge3\eta\iff \eta\le2/3.
\end{aligned}
$$

The third score stays at $-1$, already correct. Every rate in $[1/3,2/3]$ works. Both endpoints are allowed because the row that lands on zero in each case has label 1. A smaller rate leaves $x$ wrong. A larger rate changes $u$ to the wrong class.

<!-- page -->

### 6. A hidden unit goes quiet

**Forward pass.** Use $A$ for the single row of inputs to ReLU. Multiplying the two columns of $W$ by the input and adding the zero biases gives

$$
A=(2(1)-1(1),2(0)-1(1))=(1,-1),\qquad h=(1,0).
$$

The score is $s=2(1)-3(0)-2=0$. The decision is 1 and the loss is $\ln(1+e^0)=\ln2$.

**Derivatives.** Differentiating the logarithm divides the inner derivative by the inner value. Thus $g=dL/ds=e^s/(1+e^s)=1/2$. Each output weight multiplies one hidden value. The output bias enters with coefficient 1. The derivatives are

$$
\nabla_v L=gh=(1/2,0),\qquad \partial L/\partial b=g=1/2.
$$

For the first hidden input, multiply $g$ by its output weight 2 and ReLU slope 1. For the second, use weight $-3$ and slope 0. This gives $G=((1/2)2(1),(1/2)(-3)(0))=(1,0)$. Since $A_j=x_1W_{1j}+x_2W_{2j}+c_j$, each weight derivative is $x_iG_j$ and each bias derivative is $G_j$.

$$
\nabla_W L=\begin{bmatrix}2(1)&2(0)\\-1(1)&-1(0)\end{bmatrix}
=\begin{bmatrix}2&0\\-1&0\end{bmatrix},\qquad \nabla_c L=(1,0).
$$

**One step.** Subtract a quarter of each derivative from the corresponding parameter.

$$
\begin{aligned}
W'&=\begin{bmatrix}1-2/4&0\\1+1/4&1\end{bmatrix}
=\begin{bmatrix}1/2&0\\5/4&1\end{bmatrix},\qquad c'=(-1/4,0),\\
v'&=(2-1/8,-3)=(15/8,-3),\qquad b'=-2-1/8=-17/8.
\end{aligned}
$$

Now $A'=(2(1/2)-5/4-1/4,-1)=(-1/2,-1)$. Both outputs vanish. Thus $s'=-17/8$, the decision is 0 and the loss is $\ln(1+e^{-17/8})\approx0.113$.

Both ReLU slopes and both hidden outputs are zero. This makes all derivatives for $W,c,v$ zero. Only $b$ can change, since its derivative $e^s/(1+e^s)$ remains positive for every finite score. Changing $b$ leaves the hidden inputs unchanged, so the same reasoning applies on every further step with this row alone.

<!-- page -->

### 7. Busy units, motionless weights

The identity matrix leaves the two input coordinates in place. Adding $c$ makes both positive. Thus $h=(x_1+1,x_2+1)$. With zero output weights and bias, every score is zero. The sigmoid probability is $p=1/(1+e^0)=1/2$.

Let $J$ denote the mean loss. On row $i$ the binary cross-entropy derivative with respect to the score is $p-y_i$ before averaging. Averaging over four rows gives $g_i=\partial J/\partial s_i=(1/2-y_i)/4$. The table includes the proposed third unit for later use.

| $x$ | $y$ | $(h_1,h_2)$ | $8g_i$ | $8g_i h_1$ | $8g_i h_2$ | $h_3$ |
|:--|--:|:--|--:|--:|--:|--:|
| $(0,0)$ | 0 | $(1,1)$ | 1 | 1 | 1 | 0 |
| $(0,1)$ | 1 | $(1,2)$ | $-1$ | $-1$ | $-2$ | 0 |
| $(1,0)$ | 1 | $(2,1)$ | $-1$ | $-2$ | $-1$ | 0 |
| $(1,1)$ | 0 | $(2,2)$ | 1 | 2 | 2 | $1/2$ |

**Why the parameters stay fixed.** The bias derivative sums the $g_i$. Each output weight derivative sums the products of $g_i$ and its hidden value on the same row.

$$
\begin{aligned}
\partial J/\partial b&=(1-1-1+1)/8=0,\\
\partial J/\partial v_1&=(1-1-2+2)/8=0,\\
\partial J/\partial v_2&=(1-2-1+2)/8=0.
\end{aligned}
$$

Every hidden input derivative is $g_i v_j R'(A_{ij})$. Both $v_j$ are zero, so each derivative vanishes before summing. Every entry of $\nabla_W J$ and $\nabla_c J$ is therefore zero. A plain gradient step on the full mean leaves two mistakes in place. The output predicts 1 for every row.

**A useful third unit.** Only the last row has $x_1+x_2>1.5$. There $h_3=2-1.5=1/2$. Adding this unit with zero output weight leaves the scores unchanged, but $\partial J/\partial v_3=(1/8)(1/2)=1/16$. Descent will lower the last score by reducing $v_3$.

**Choose the new weights.** Give the first two hidden values weight 1 each. Their sum is $x_1+x_2+2$. Subtract 2 to undo the hidden biases and another $1/2$ to separate count 0 from count 1. This sets $b=-5/2$. Counts 0 and 1 now give scores $-1/2$ and $1/2$.

Count 2 gives $2-1/2=3/2$ before including $h_3$. To bring this down to $-1/2$, require $v_3(1/2)=-1/2-3/2=-2$. Thus $v_3=-4$. With $v=(1,1,-4)$ the predictions are $0,1,1,0$ as required.

<!-- page -->

### 8. The cheapest error

**Find the shared point.** Write $A,B,C,D$ for the input vectors. Let $p$ be the weight on C and $q$ the weight on B. The required equality is

$$
(1-p)A+pC=qB+(1-q)D.
$$

The left side is $(4p,3p)$ and the right side is $(4q,1-q)$. Equate first coordinates, then second coordinates.

$$
4p=4q\ \Rightarrow\ p=q,\qquad
3p=1-q=1-p\ \Rightarrow\ 4p=1\ \Rightarrow\ p=q=1/4.
$$

The shared point is $P=(4/4,3/4)=(1,3/4)$. All four weights are strictly positive.

**Evaluate its score two ways.** For an affine score $s(x)=w\cdot x+b$, any two inputs $u,z$ and number $r$ satisfy

$$
\begin{aligned}
s((1-r)u+rz)&=(1-r)w\cdot u+r w\cdot z+b\\
&=(1-r)(w\cdot u+b)+r(w\cdot z+b)\\
&=(1-r)s(u)+rs(z).
\end{aligned}
$$

The bias survives because $(1-r)b+rb=b$. If both positive cases are correct, $s(P)=3s(A)/4+s(C)/4\ge0$. If both negative cases are correct, $s(P)=s(B)/4+3s(D)/4<0$. One score cannot satisfy both. At least one mistake is necessary, so the cost is at least 2.

**Reach the lower bound.** Try $s=x_1-x_2$. The four scores in order are $0-0=0$, $4-0=4$, $4-3=1$ and $0-1=-1$. The predictions are $1,1,1,0$. Only B is wrong. This achieves cost 2.

**Remove the error.** Both A and C lie on the line $3x_1-4x_2=0$. Call this expression $t$. Its values are $0,12,12-12=0,-4$. We want to reject large departures on either side. Use $h_1=R(t)$, $h_2=R(-t)$ and score $1-h_1-h_2$. For $t\ge0$ the sum $h_1+h_2$ equals $t$. For $t<0$ it equals $-t$. The scores are $1,1-12=-11,1,1-4=-3$. All four decisions are correct, so the cost is zero.

<!-- page -->

### 9. Identical predictions, different training

**Show the scores agree.** Let $a=wt+c$ and mark the rescaled version with a tilde. Then $\tilde a=(\lambda w)t+\lambda c=\lambda a$. Since $\lambda>0$, the sign of $a$ is preserved. For $a\le0$ both $R(\lambda a)$ and $\lambda R(a)$ are zero. For $a>0$ both equal $\lambda a$. Hence

$$
\tilde h=\lambda h,\qquad
\tilde s=(v/\lambda)(\lambda h)+b=vh+b=s.
$$

**Compute a step.** The original parameters are $(1,0,2,-2)$ and the rescaled ones are $(2,0,1,-2)$. At $t=1$ the first gives $a=1$ and $s=2(1)-2=0$. The second gives $\tilde a=2$ and $\tilde s=1(2)-2=0$. Both have ReLU slope 1 and loss derivative $g=e^0/(1+e^0)=1/2$ with respect to their scores.

The score multiplies the hidden value by $v$, then adds $b$. The hidden input multiplies $w$ by $t$, then adds $c$. Applying the chain rule in order gives

$$
\begin{aligned}
\partial L/\partial w&=g vR'(a)t,&
\partial L/\partial c&=g vR'(a),\\
\partial L/\partial v&=g h,&
\partial L/\partial b&=g.
\end{aligned}
$$

In the first version these are $(1,1,1/2,1/2)$ since $gv=1$ and $gh=1/2$. In the second they are $(1/2,1/2,1,1/2)$ since $g\tilde v=1/2$ and $g\tilde h=1$. Subtract a quarter of each derivative.

| Parameter | Original after step | Rescaled after step |
|:--|:--|:--|
| $w$ | $1-1/4=3/4$ | $2-1/8=15/8$ |
| $c$ | $0-1/4=-1/4$ | $0-1/8=-1/8$ |
| $v$ | $2-1/8=15/8$ | $1-1/4=3/4$ |
| $b$ | $-2-1/8=-17/8$ | $-2-1/8=-17/8$ |

The new hidden values are $R(3/4-1/4)=1/2$ and $R(15/8-1/8)=7/4$. The new scores differ.

$$
\begin{aligned}
s'&=(15/8)(1/2)-17/8=(15-34)/16=-19/16,\\
\tilde s'&=(3/4)(7/4)-17/8=(21-34)/16=-13/16.
\end{aligned}
$$

<!-- page -->

### 9 continued · Match the learning rates

For general $\lambda>0$, the two copies start with the same score and the same $g$. Since $a\ne0$ and $\lambda a$ has the same sign, $R'(\lambda a)=R'(a)$. Insert the new parameter values into the derivative formulas.

- The derivatives for $\tilde w$ and $\tilde c$ contain $\tilde v=v/\lambda$. Each derivative is $1/\lambda$ times its original value.
- The derivative for $\tilde v$ contains $\tilde h=\lambda h$. It is $\lambda$ times its original value.
- The derivative for $\tilde b$ is still $g$.

Let $D_w$ denote the original derivative for $w$, and write $\eta$ for the original learning rate. We want $\tilde w'=\lambda w'$. If the rescaled copy uses rate $\eta_w$, this requires

$$
\begin{aligned}
\lambda w-\eta_w D_w/\lambda&=\lambda(w-\eta D_w),\\
\lambda w-\eta_w D_w/\lambda&=\lambda w-\lambda\eta D_w,\\
\eta_w D_w/\lambda&=\lambda\eta D_w.
\end{aligned}
$$

Matching the coefficients of $D_w$ gives $\eta_w/\lambda=\lambda\eta$, so $\eta_w=\lambda^2\eta$. This works even when $D_w=0$. The bias $c$ scales exactly like $w$ and has the same derivative scaling, so choose $\eta_c=\lambda^2\eta$ too.

For $v$ we need $\tilde v'=v'/\lambda$. Calling its original derivative $D_v$ gives

$$
\begin{aligned}
v/\lambda-\eta_v\lambda D_v&=(v-\eta D_v)/\lambda,\\
\eta_v\lambda D_v&=\eta D_v/\lambda.
\end{aligned}
$$

Matching coefficients gives $\eta_v\lambda=\eta/\lambda$, hence $\eta_v=\eta/\lambda^2$. For the unchanged bias choose $\eta_b=\eta$.

**Check with the numbers.** At $\lambda=2$ and $\eta=1/4$, the four rates are $1,1,1/16,1/4$. The rescaled copy’s new parameters become

$$
(2-1/2,\ 0-1/2,\ 1-1/16,\ -2-1/8)=(3/2,-1/2,15/16,-17/8).
$$

The hidden value is $R(3/2-1/2)=1$. The score is $15/16-17/8=-19/16$, exactly the original version’s updated score. The two versions started with identical scores. A common rate made their scores diverge. The adjusted rates preserve the relation between the parameters.

<!-- page -->

### 10. Four switches, then any number

All hidden units see the same sum $k=x_1+\cdots+x_n$. Give every input-to-hidden weight value 1 and give hidden unit $j$ bias $-j$. This makes its output $h_j(k)=R(k-j)$, as required.

**Start at count zero.** Every index $j$ is nonnegative. Thus $h_j(0)=R(-j)=0$ for all units. The score at zero is $b$, so choose $b=a_0$.

**Move by one count.** Take an integer $k$ from 0 through $n-1$. Compare $h_j(k+1)$ with $h_j(k)$.

- For $j\le k$, both $k+1-j$ and $k-j$ are nonnegative. The output rises by $(k+1-j)-(k-j)=1$.
- For $j>k$, integer indices give $j\ge k+1$. Both $k+1-j$ and $k-j$ are nonpositive. Both outputs are zero, so their difference is zero.

When we subtract the two scores, the bias cancels. Only units numbered 0 through $k$ contribute.

$$
\begin{aligned}
s(k+1)-s(k)
&=\sum_{j=0}^{n-1} v_j\big[h_j(k+1)-h_j(k)\big]\\
&=\sum_{j=0}^{k}v_j.
\end{aligned}
$$

Let $d_k=a_{k+1}-a_k$ denote the desired change. For $k=0$ we need $v_0=d_0=a_1-a_0$. For each $1\le k\le n-1$, subtract the preceding required change from the current one.

$$
\begin{aligned}
d_k-d_{k-1}
&=(v_0+\cdots+v_{k-1}+v_k)-(v_0+\cdots+v_{k-1})=v_k,\\
v_k&=(a_{k+1}-a_k)-(a_k-a_{k-1})\\
&=a_{k+1}-2a_k+a_{k-1}.
\end{aligned}
$$

**Verify the construction.** The sum of the weights up to $k$ is $d_0+(d_1-d_0)+\cdots+(d_k-d_{k-1})=d_k$, since all earlier changes cancel. For $k=0$ the sum is just $d_0$. Starting from $s(0)=a_0$, each step takes $s(k)=a_k$ to $s(k+1)=a_k+d_k=a_{k+1}$. This proves every score is correct, including when $n=1$ and only $v_0$ is needed.

<!-- page -->

### 10 continued · An odd number of switches

For four switches the desired scores in count order are $(-1,1,-1,1,-1)$. Start at $b=-1$. The changes are

$$
\begin{aligned}
d_0&=1-(-1)=2,& d_1&=-1-1=-2,\\
d_2&=1-(-1)=2,& d_3&=-1-1=-2.
\end{aligned}
$$

Thus $v_0=2$, $v_1=-2-2=-4$, $v_2=2-(-2)=4$ and $v_3=-2-2=-4$. The first matrix has four input rows and four hidden columns, all entries equal to 1. The four hidden biases are $(0,-1,-2,-3)$.

**Check every possible count.** For each row, subtract $0,1,2,3$ from the count and replace all negative results by zero. Multiply by the output weights and add $-1$.

| $k$ | $(h_0,h_1,h_2,h_3)$ | Score | Decision |
|--:|:--|:--|--:|
| 0 | $(0,0,0,0)$ | $-1$ | 0 |
| 1 | $(1,0,0,0)$ | $-1+2=1$ | 1 |
| 2 | $(2,1,0,0)$ | $-1+4-4=-1$ | 0 |
| 3 | $(3,2,1,0)$ | $-1+6-8+4=1$ | 1 |
| 4 | $(4,3,2,1)$ | $-1+8-12+8-4=-1$ | 0 |

Every binary input has one of these five counts. The network detects **odd parity**, meaning an odd number of switches are on.

**Can one unit be removed?** Removal has the same effect as setting that unit’s output weight to zero. Count zero fixes the bias. The first score change fixes $v_0$, and each successive pair of changes fixes the next weight by subtraction. Therefore any exact solution using these fixed hidden functions must have the four weights computed above. All four are nonzero, so no unit can be removed.

The proof depends on the specified hidden functions and exact scores. A different choice of hidden units or a requirement on decisions alone would need its own analysis.

> **Bridge to Chapter 12.** We used ReLU to keep a surplus and discard a deficit. That choice also blocked some derivatives completely. Chapter 12 compares ReLU with GELU and SwiGLU. You will plot their responses and trace how a change in the input affects the signal passed to the next layer.
