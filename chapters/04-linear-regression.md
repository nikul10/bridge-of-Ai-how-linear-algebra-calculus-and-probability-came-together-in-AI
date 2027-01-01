# Chapter 4 · Linear Regression

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 1 · Learning setup**

## 1. Why it matters in AI

In Chapter 3 we gave a rent calculator a rate of 12 dollars per square meter. We estimated everything else around it. A housing analyst might reasonably ask, “Where did the 12 come from?”

Here are five apartments with signed leases. Each belongs to a different household. The figures are invented for teaching. Area is in square meters and monthly rent is in US dollars.

| Apartment | A | B | C | D | E |
|:--|--:|--:|--:|--:|--:|
| Floor area | 30 | 40 | 50 | 60 | 70 |
| Signed rent | 700 | 760 | 860 | 1,000 | 1,180 |

From A to B, ten additional square meters accompany 60 more dollars in rent. That suggests 6 dollars per square meter. From D to E, the same increase in area accompanies 180 more dollars. That suggests 18. Which rate should we use for an apartment of 55 square meters?

**Regression** means predicting a numerical quantity from information we have. **Simple linear regression** fits a straight line using one input. We will give the phrase “best line” a precise meaning, derive its two settings and check the answer three ways.

### A real example with an imperfect line

The [cars dataset in R](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/cars.html) records the speeds of cars and their stopping distances in 50 observations from the 1920s. Among the first four observations, two cars at 4 miles per hour stopped in 2 and 10 feet. Two observations at 7 miles per hour give 4 and 22 feet.

A rule that uses speed alone must give the same answer to both observations at the same speed. It is impossible to hit all four observations exactly. We can still choose a line by making a clearly specified kind of mistake as small as possible. Exercise 4 will use those four historical observations. They are a teaching example and should never be used to set modern driving distances.

### The connection to larger models

An AI system might use thousands of inputs to predict energy demand or the length of a trip. A simple line gives us a reference prediction we can inspect. It also gives us an exact answer against which to check a program that learns by taking small steps.

> **A puzzle to keep in mind.** Our five-apartment line will miss every single training rent. You will prove that no other straight line can give a smaller total squared error. You will also find a pattern in what it misses.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Reading a straight line

Let $x$ be an input, $y$ the observed answer and $\hat y$ the predicted answer. The hat means “estimate.” In the rental problem, $x$ is floor area and both $y$ and $\hat y$ are monthly rents. A straight line has the form

$$
\hat y=b+wx.
$$

The **intercept** $b$ is the height of the line when $x=0$. The **slope** $w$ is the change in its height for a one-unit increase in $x$. These are the two **parameters**, numbers that determine a particular line.

Let $h$ be a change in area. Write $f(x)$ for the prediction at area $x$. Holding the parameters fixed and subtracting the old prediction from the new one gives

$$
\begin{aligned}
f(x+h)-f(x)
&=[b+w(x+h)]-[b+wx]\\
&=b+wx+wh-b-wx\\
&=(b-b)+(wx-wx)+wh\\
&=wh.
\end{aligned}
$$

For $h\ne0$, meaning that $h$ is nonzero, divide both sides by $h$. This gives $[f(x+h)-f(x)]/h=w$. The slope is a ratio of changes. In this example its units are monthly dollars per square meter.

### 2.2 Means and centered numbers

With $n$ observations, the index $i$ names a row from 1 through $n$. The symbol $\sum$ instructs us to add. A bar denotes a mean.

$$
\bar x=\frac{1}{n}\sum_{i=1}^n x_i=\frac{x_1+\cdots+x_n}{n}.
$$

To **center** an observation, subtract the mean. If the areas are 30, 40 and 50, then $\bar x=(30+40+50)/3=120/3=40$. The centered areas are $-10,0,10$. They add to zero. This property always holds because

$$
\begin{aligned}
\sum_{i=1}^n(x_i-\bar x)
&=\sum_{i=1}^n x_i-\sum_{i=1}^n\bar x\\
&=n\bar x-n\bar x=0.
\end{aligned}
$$

The first sum equals $n\bar x$ by the definition of the mean. The second sum repeats the same constant $\bar x$ exactly $n$ times. The identical argument works for the rents $y_i$ and their mean $\bar y$.

<!-- page -->

### 2.3 How a square reveals a minimum

A real number multiplied by itself is never negative. If we can rewrite a cost as a fixed number plus a positive multiple of a square, we know its smallest possible value. We can attain it if the adjustable number makes the square zero.

For any two numbers $u$ and $v$, distribute each term of the first bracket over the second.

$$
\begin{aligned}
(u-v)^2&=(u-v)(u-v)\\
&=u(u-v)-v(u-v)\\
&=u^2-uv-vu+v^2\\
&=u^2-2uv+v^2.
\end{aligned}
$$

The reverse trick is **completing the square**. For example, the expression $t^2-6t+13$ contains $-2\times3\times t$. Add and subtract $3^2=9$ to expose the square.

$$
\begin{aligned}
t^2-6t+13
&=t^2-2(3)t+9-9+13\\
&=(t-3)^2+4.
\end{aligned}
$$

The smallest value is 4, reached at $t=3$. Every other $t$ makes the square positive. We will use this trick with a whole dataset hidden inside the coefficients.

### 2.4 A derivative measures local change

The **derivative** of a function $g$ at $t$, written $g'(t)$, measures how rapidly the output changes as the input changes near $t$. A **limit** is the value an expression approaches as its input approaches a specified point. For a nonzero step $h$, compute the change per unit step, then let $h$ approach zero. For $g(t)=t^2$,

$$
\begin{aligned}
\frac{g(t+h)-g(t)}{h}
&=\frac{(t+h)^2-t^2}{h}\\
&=\frac{t^2+2th+h^2-t^2}{h}\\
&=\frac{h(2t+h)}{h}=2t+h.
\end{aligned}
$$

As $h$ approaches 0, $2t+h$ approaches $2t$. Therefore $g'(t)=2t$. We canceled $h$ while it was nonzero. We never divided by zero.

A **partial derivative** changes one parameter while holding the other fixed. We write $\partial J/\partial b$ for the rate of change of a cost $J$ as $b$ changes and $w$ stays fixed. We will calculate both partial derivatives directly by taking small steps.

<!-- page -->

### 2.5 Vectors, dot products and matrices

A **vector** is an ordered list of numbers. Bold letters name vectors, which we write as columns. A **matrix** is a rectangular table. Its **shape** is the number of rows followed by the number of columns. A superscript $\mathsf T$ means **transpose**, an operation that exchanges rows and columns.

The **dot product** of two equal-length vectors multiplies matching entries and adds the products. Let $\mathbf u$ and $\mathbf v$ be the columns below.

$$
\mathbf u=\begin{bmatrix}1\\2\\3\end{bmatrix},\qquad
\mathbf v=\begin{bmatrix}1\\-2\\1\end{bmatrix}.
$$

Transposing the first vector gives a row. Its product with the second column is

$$
\begin{aligned}
\mathbf u^{\mathsf T}\mathbf v
&=\begin{bmatrix}1&2&3\end{bmatrix}\begin{bmatrix}1\\-2\\1\end{bmatrix}\\
&=1(1)+2(-2)+3(1)\\
&=1-4+3=0.
\end{aligned}
$$

Two vectors with zero dot product are called **orthogonal**. For nonzero vectors in the plane this means they meet at a right angle. The dot-product test works with any number of entries.

The **squared length** of a vector, written $\|\mathbf v\|^2$, is its dot product with itself. Here $\|\mathbf v\|^2=1^2+(-2)^2+1^2=1+4+1=6$. Its length is $\sqrt6$, the nonnegative number whose square is 6.

### 2.6 One multiplication, many predictions

For two apartments, collect the constant 1 and the area in a matrix $A$. Collect the intercept and slope in a column $\boldsymbol\beta$ (bold Greek beta). Each row of the matrix takes a dot product with that column.

$$
A\boldsymbol\beta=
\begin{bmatrix}1&30\\1&40\end{bmatrix}
\begin{bmatrix}b\\w\end{bmatrix}
=\begin{bmatrix}1b+30w\\1b+40w\end{bmatrix}
=\begin{bmatrix}b+30w\\b+40w\end{bmatrix}.
$$

The column of ones adds the same intercept once per apartment. Its position matters. We put the ones first, so our parameter column always lists the intercept first. In Section 7 this convention will help us compare two independent implementations.

<!-- page -->

## 3. Intuition — a ruler and five springs

Imagine marking each lease on a board. An apartment’s horizontal position is its area. Its height is the signed monthly rent. Lay a straight ruler across the board.

Attach a small spring between each mark and the point on the ruler directly above or below it. Imagine guides that keep every spring vertical as you slide or tilt the ruler. A spring is relaxed when the mark touches the ruler. A spring twice as far from its relaxed position stores four times as much energy.

If all the springs have the same stiffness and the ruler can settle freely, which position gives the smallest total stored energy? That is our line-fitting problem.

![Observed monthly rents and the fitted straight line. Vertical segments connect each observed rent to its prediction at the same floor area.](figures/ch04-rent-fit.svg)

*Figure 4.1 · For the 50-square-meter apartment, the observed rent is 860 dollars and the line gives 900. The vertical gap is 40 dollars.*

### Two ways to move the ruler

**Slide it.** Keep its tilt and move the whole ruler upward. This raises every prediction by the same amount. If most of the pull is upward, a small upward slide relieves some tension.

**Tilt it around the middle.** Keep the height at the average area fixed. Raising the right end lowers the left end. A mark far from the middle moves the balance more than an equally large miss near the middle. This gives the horizontal position a role in choosing the tilt.

### Why vertical gaps?

The question supplies an area and asks for a rent. The model must answer at that exact area. The shortest path from a point to a tilted line would generally change the area as well as the rent. That would measure a different kind of error.

The springs are a way to picture the cost. The algebra on the next pages will tell us precisely how to set the ruler, including what happens when every apartment has the same area.

<!-- page -->

## 4. Formal definitions

### 4.1 Ordinary least squares

We have $n>0$ training pairs $(x_i,y_i)$, one per row. The **input** $x_i$ is a feature known at prediction time. The **target** is the quantity we want to predict. The **label** $y_i$ is its recorded value. For proposed parameters $b,w$, define

$$
\hat y_i=b+wx_i,\qquad e_i=y_i-\hat y_i=y_i-b-wx_i.
$$

The **residual** $e_i$ is positive when the line predicts too little and negative when it predicts too much. In this chapter a residual always means observed minus predicted.

**Ordinary least squares** (OLS) chooses parameters to minimize the sum of the squared residuals. We call this sum $J$, our **objective function**, and also abbreviate it as SSE, for sum of squared errors.

$$
\boxed{J(b,w)=\sum_{i=1}^n e_i^2=\sum_{i=1}^n(y_i-b-wx_i)^2.}
$$

Ordinary here means that all rows count equally in the sum. There is no additional charge for large parameters. A **fit** is the result of choosing the parameters on training data. A star indicates a minimizing value. Thus $(b^*,w^*)$ denotes a pair for which $J(b^*,w^*)$ is no larger than $J(b,w)$ for any permitted pair.

Two related summaries are the **mean squared error** (MSE) and the **root mean squared error** (RMSE).

$$
\mathrm{MSE}=\frac{J}{n},\qquad
\mathrm{RMSE}=\sqrt{\frac{J}{n}}.
$$

For fixed $n>0$, dividing by $n$ and taking a square root both preserve the ordering of nonnegative costs. The same line minimizes all three. SSE and MSE have squared rent units. RMSE has the same units as rent.

**Why square?** Squares keep positive and negative mistakes from canceling. A miss of 40 dollars costs $40^2=1{,}600$ and a miss of 20 costs $20^2=400$. The first is twice as large and costs four times as much. This is a modeling choice. Chapter 6 will compare it with alternatives.

> **What we have assumed so far.** We chose a straight line, an intercept, fixed observed inputs and equal treatment of the training rows. We have made no assumption about a particular probability distribution for the errors. Finding a minimum on a fixed table is an algebra problem.

<!-- page -->

### 4.2 Three sums that describe the data

Denote the means by $\bar x$ and $\bar y$. Use $u_i=x_i-\bar x$ for the centered feature and $v_i=y_i-\bar y$ for the centered label. Define the following sums. Throughout this section an unmarked sum runs from $i=1$ through $n$.

| Symbol | Definition | What it measures |
|:--|:--|:--|
| $S_{xx}$ | $\sum_i u_i^2$ | Spread of the areas around their mean |
| $S_{xy}$ | $\sum_i u_iv_i$ | Whether areas and rents tend to move together |
| $S_{yy}$ | $\sum_i v_i^2$ | Spread of rents around their mean |

A large apartment with above-average rent has $u_i>0$ and $v_i>0$, giving a positive product. A small apartment with below-average rent has two negative differences, also giving a positive product. The product is negative when area and rent lie on opposite sides of their means. A point exactly at the mean area contributes zero to $S_{xy}$.

The ratio $S_{xy}/S_{xx}$ has units of monthly dollars per square meter. The numerator contains area times rent. The denominator contains area squared. One area factor cancels. These are the units of a slope. In Section 5 we will prove why this ratio gives the correct value when $S_{xx}>0$.

### 4.3 Multiple linear regression

**Multiple linear regression** uses several input features to predict one numerical output. With $d$ features, write $x_{ij}$ for feature $j$ of row $i$ and $w_j$ for its weight.

$$
\hat y_i=b+\sum_{j=1}^{d}w_jx_{ij}.
$$

A **design matrix** $A$ collects the input columns used by a model. Include a first column of ones for the intercept, giving $n$ rows and $d+1$ columns. Let $\boldsymbol\beta$ contain $b$ and the $d$ weights, in that order. Let $\mathbf y$ be the column of labels and $\mathbf e$ the column of residuals. Then

$$
\hat{\mathbf y}=A\boldsymbol\beta,\qquad
\mathbf e=\mathbf y-A\boldsymbol\beta,\qquad
J(\boldsymbol\beta)=\|\mathbf y-A\boldsymbol\beta\|^2.
$$

The word **linear** refers to how the unknown parameters enter the prediction. For instance, we can create a second feature by squaring the first. The formula $b+w_1x+w_2x^2$ gives a curve as a function of $x$. It remains a linear regression in the parameters because each parameter multiplies a known column and the contributions are added.

<!-- page -->

## 5. Deriving the least-squares solution

### 5.1 First find the height for any slope

Fix a slope $w$ temporarily. We are still free to slide the line up or down. Call its height at the average area $a$. Then $a=b+w\bar x$. Subtract $w\bar x$ from both sides to get $b=a-w\bar x$. Rewrite the prediction.

$$
\begin{aligned}
b+wx_i
&=a-w\bar x+wx_i\\
&=a+w(x_i-\bar x)\\
&=a+wu_i.
\end{aligned}
$$

The label is $y_i=\bar y+v_i$. Subtract the prediction. Separate the part that depends on the row from the part shared by all rows.

$$
\begin{aligned}
e_i&=\bar y+v_i-a-wu_i\\
&=(v_i-wu_i)+(\bar y-a).
\end{aligned}
$$

The first bracket sums to zero. Both $u_i$ and $v_i$ are centered.

$$
\sum_i(v_i-wu_i)=\sum_i v_i-w\sum_i u_i=0-w(0)=0.
$$

Now square the residuals and add. The constant $(\bar y-a)^2$ appears once for every row.

$$
\begin{aligned}
J(b,w)
&=\sum_i[(v_i-wu_i)+(\bar y-a)]^2\\
&=\sum_i\big[(v_i-wu_i)^2+2(v_i-wu_i)(\bar y-a)+(\bar y-a)^2\big]\\
&=\sum_i(v_i-wu_i)^2+2(\bar y-a)\sum_i(v_i-wu_i)+n(\bar y-a)^2\\
&=\sum_i(v_i-wu_i)^2+n(\bar y-a)^2.
\end{aligned}
$$

With $w$ fixed, the first sum is fixed. The final term is nonnegative and equals zero only at $a=\bar y$. Write $b(w)$ for the best intercept at slope $w$. Substituting that height into $b=a-w\bar x$ gives

$$
\boxed{b(w)=\bar y-w\bar x.}
$$

Every best-height line therefore passes through $(\bar x,\bar y)$, the point of the two sample means. The ruler now has a pivot. Any vertical displacement of $k$ dollars from that height adds $nk^2$ to the cost. A 10-dollar displacement on five rows adds $5(10)^2=500$ squared dollars, whichever way we move.

<!-- page -->

### 5.2 Now choose the slope

Keep the line at its best height. Write $F(w)=J(b(w),w)$ for the cost when we change the slope and adjust the intercept to keep the line through the means. From the previous page,

$$
\begin{aligned}
F(w)&=\sum_i(v_i-wu_i)^2\\
&=\sum_i\big[v_i^2-2wu_iv_i+w^2u_i^2\big]\\
&=\sum_i v_i^2-2w\sum_i u_iv_i+w^2\sum_i u_i^2\\
&=S_{yy}-2wS_{xy}+w^2S_{xx}.
\end{aligned}
$$

Suppose $S_{xx}>0$. We can divide by it. Factor it out of the two terms containing $w$.

$$
F(w)=S_{yy}+S_{xx}\left(w^2-2w\frac{S_{xy}}{S_{xx}}\right).
$$

For legibility let $q=S_{xy}/S_{xx}$. Complete the square by adding and subtracting $q^2$ inside the parentheses.

$$
\begin{aligned}
F(w)&=S_{yy}+S_{xx}(w^2-2wq)\\
&=S_{yy}+S_{xx}(w^2-2wq+q^2-q^2)\\
&=S_{yy}+S_{xx}\big[(w-q)^2-q^2\big]\\
&=S_{yy}-S_{xx}q^2+S_{xx}(w-q)^2\\
&=S_{yy}-\frac{S_{xy}^2}{S_{xx}}+
S_{xx}\left(w-\frac{S_{xy}}{S_{xx}}\right)^2.
\end{aligned}
$$

In the last line we used $S_{xx}q^2=S_{xx}S_{xy}^2/S_{xx}^2=S_{xy}^2/S_{xx}$. Only the last square depends on the proposed slope. Its multiplier is positive. The unique minimum occurs at $w=q$. Using the best-height intercept gives

$$
\boxed{
w^*=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2},
\qquad b^*=\bar y-w^*\bar x.
}
$$

This is a **closed-form solution**, a formula that gives the answer directly from the data. Compute the two means, center the columns, form the two sums, divide and recover the intercept. No search over candidate slopes is necessary.

<!-- page -->

### 5.3 Prove that the answer is best among all lines

A **global minimum** is a cost no greater than the cost of any allowed alternative. We can prove the property for both adjustable numbers together.

Write $J^*=S_{yy}-S_{xy}^2/S_{xx}$ for the cost at the fitted line. The first derivation separated the cost of changing height from the cost of changing slope. The second separated the cost of changing slope from the minimum. Put the two identities together.

$$
\begin{aligned}
J(b,w)&=F(w)+n(\bar y-a)^2\\
&=J^*+S_{xx}(w-w^*)^2+n(\bar y-a)^2\\
&=J^*+S_{xx}(w-w^*)^2+n(b+w\bar x-\bar y)^2.
\end{aligned}
$$

The last equality uses $a=b+w\bar x$ and the fact that reversing a difference leaves its square unchanged. Subtract $J^*$.

$$
\boxed{J(b,w)-J^*=S_{xx}(w-w^*)^2+n(b+w\bar x-\bar y)^2.}
$$

Read the two charges separately.

1. The first charges for the wrong tilt. With $S_{xx}>0$ it vanishes only when $w=w^*$.
2. The second charges for the wrong height at the mean input. With $n>0$ it vanishes only when $b+w\bar x=\bar y$.

Both charges are nonnegative. A line that pays neither must have $w=w^*$ and $b=\bar y-w^*\bar x=b^*$. Thus the fitted line is the unique global minimizer.

### What if the denominator is zero?

The sum $S_{xx}=\sum_i(x_i-\bar x)^2$ is zero exactly when every term is zero. That happens when all inputs have a common value $c$. Every proposed line then predicts a single training value $b+wc$. The best value is $\bar y$ by Section 5.1. Any pair satisfying

$$
b+wc=\bar y,\qquad\text{or equivalently}\qquad b=\bar y-wc
$$

achieves the same minimum. The predicted training value is determined, but the slope is **not identifiable**, meaning these observations cannot tell us which slope generated the fitted value.

For example, if every area is 50 and mean rent is 900, both $300+12x$ and $400+10x$ predict 900 at 50. They predict 1,020 and 1,000 at 60. No amount of arithmetic on the original rows can decide between those two predictions at 60.

<!-- page -->

### 5.4 Calculus route — change one setting at a time

The algebra already proves which line wins. Calculus answers a different question that will matter in Chapter 5. If we stand at a proposed line, how fast does the cost change when we adjust one of its settings?

At the proposed $b,w$, write $e_i=y_i-b-wx_i$. Change $b$ to $b+h$, with $h\ne0$. The new residual is $y_i-(b+h)-wx_i=e_i-h$. The total cost changes by

$$
\begin{aligned}
J(b+h,w)-J(b,w)
&=\sum_i\big[(e_i-h)^2-e_i^2\big]\\
&=\sum_i\big[e_i^2-2he_i+h^2-e_i^2\big]\\
&=\sum_i(-2he_i+h^2)\\
&=-2h\sum_i e_i+nh^2.
\end{aligned}
$$

Divide by $h$, then let $h$ approach zero. The term $nh$ vanishes.

$$
\frac{J(b+h,w)-J(b,w)}{h}=-2\sum_i e_i+nh,
\qquad
\boxed{\frac{\partial J}{\partial b}=-2\sum_i e_i.}
$$

Now keep $b$ fixed and change $w$ to $w+h$. The new residual is $y_i-b-(w+h)x_i=e_i-hx_i$. The extra factor $x_i$ comes from changing the rate applied to that apartment’s area.

$$
\begin{aligned}
J(b,w+h)-J(b,w)
&=\sum_i\big[(e_i-hx_i)^2-e_i^2\big]\\
&=\sum_i\big[e_i^2-2hx_ie_i+h^2x_i^2-e_i^2\big]\\
&=-2h\sum_i x_ie_i+h^2\sum_i x_i^2.
\end{aligned}
$$

Divide by $h$ again. The finite sum of input squares stays fixed while $h$ approaches zero.

$$
\begin{aligned}
\frac{J(b,w+h)-J(b,w)}{h}
&=-2\sum_i x_ie_i+h\sum_i x_i^2,\\
\frac{\partial J}{\partial w}&=-2\sum_i x_ie_i.
\end{aligned}
$$

The **gradient** is the column of partial derivatives in parameter order. Its two entries measure a common slide and a change in slope about $x=0$. The minus signs arise because increasing a prediction reduces the signed residual $y_i-\hat y_i$.

<!-- page -->

### 5.5 Solve the two balance equations

At an unconstrained minimum of our differentiable cost, both partial derivatives must vanish. To see why, suppose one derivative were positive. For a small negative step the change per unit step would still be positive, making the actual change negative. We could lower the cost. A negative derivative would let us lower it with a positive step. Both possibilities contradict minimality.

Set the derivatives from Section 5.4 to zero and divide both equations by $-2$. At the minimum,

$$
\sum_i e_i=0,\qquad \sum_i x_ie_i=0.
$$

**First balance.** Expand the first sum and isolate $b$.

$$
\begin{aligned}
0&=\sum_i(y_i-b-wx_i)\\
&=\sum_i y_i-nb-w\sum_i x_i\\
&=n\bar y-nb-wn\bar x,\\
0&=\bar y-b-w\bar x,\\
b&=\bar y-w\bar x.
\end{aligned}
$$

**Second balance.** Subtract $\bar x$ times the first zero sum from the second. This changes the pivot to the mean area.

$$
\begin{aligned}
0&=\sum_i x_i e_i-\bar x\sum_i e_i\\
&=\sum_i(x_i-\bar x)e_i\\
&=\sum_i u_i e_i.
\end{aligned}
$$

Substitute the first balance into each residual, then use the second.

$$
\begin{aligned}
e_i&=y_i-(\bar y-w\bar x)-wx_i\\
&=(y_i-\bar y)-w(x_i-\bar x)=v_i-wu_i,\\
0&=\sum_i u_i(v_i-wu_i)\\
&=\sum_i u_iv_i-w\sum_i u_i^2=S_{xy}-wS_{xx},\\
wS_{xx}&=S_{xy}.
\end{aligned}
$$

For $S_{xx}>0$ we recover $w^*=S_{xy}/S_{xx}$ and $b^*=\bar y-w^*\bar x$. The completed squares in Section 5.3 prove that this point really minimizes the cost. A zero gradient alone need not certify a minimum for an arbitrary function.

**A diagnostic you can use.** With an intercept, fitted training residuals sum to zero. They also have zero dot product with the input column. Both statements concern an exact ordinary least-squares fit on its training data. Test residuals have no obligation to balance.

<!-- page -->

### 5.6 Linear algebra route — one equation for many features

Now let the design matrix $A$ have $n$ rows and $p=d+1$ columns, including the intercept column. Write $A_{ij}$ for its entry in row $i$, column $j$. The parameter $\beta_j$ multiplies column $j$, so $\beta_1=b$. Use $k$ to mark a particular column whose coefficient we change.

$$
\hat y_i=\sum_{j=1}^p A_{ij}\beta_j,\qquad
e_i=y_i-\sum_{j=1}^p A_{ij}\beta_j.
$$

Changing just $\beta_k$ by $h$ changes the prediction in row $i$ by $hA_{ik}$. Its residual becomes $e_i-hA_{ik}$. Let $\Delta J$ denote the new cost minus the old cost. Expand, divide by the nonzero step and take the limit.

$$
\begin{aligned}
\Delta J&=\sum_i\big[(e_i-hA_{ik})^2-e_i^2\big]\\
&=\sum_i\big[-2hA_{ik}e_i+h^2A_{ik}^2\big],\\
\frac{\Delta J}{h}&=-2\sum_i A_{ik}e_i+h\sum_i A_{ik}^2,\\
\frac{\partial J}{\partial\beta_k}&=-2\sum_i A_{ik}e_i.
\end{aligned}
$$

Setting each partial derivative to zero means every column of $A$ has zero dot product with the residual vector. Row $k$ of $A^{\mathsf T}$ is column $k$ of $A$ written horizontally. Therefore the $k$th entry of $A^{\mathsf T}\mathbf e$ is exactly $\sum_i A_{ik}e_i$. Stack the $p$ conditions, writing $\mathbf 0$ for the vector of $p$ zeros.

$$
\begin{aligned}
A^{\mathsf T}\mathbf e&=\mathbf 0,\\
A^{\mathsf T}(\mathbf y-A\boldsymbol\beta)&=\mathbf 0,\\
A^{\mathsf T}\mathbf y-A^{\mathsf T}A\boldsymbol\beta&=\mathbf 0,\\
\boxed{A^{\mathsf T}A\boldsymbol\beta=A^{\mathsf T}\mathbf y.}
\end{aligned}
$$

These are the **normal equations**. Here “normal” refers to perpendicularity. Each column is perpendicular to the residual. The derivation does not require a particular distribution of errors.

**Shape check.** The transpose has shape $p\times n$. Its product with $A$ has shape $p\times p$. Multiplying that square matrix by a $p$-entry parameter column gives a $p$-entry column, just like $A^{\mathsf T}\mathbf y$.

<!-- page -->

### 5.7 Why the normal equations solve the problem

A **linear combination** of columns adds those columns after multiplying each by a number. The **column space** of $A$ is the set of all such combinations. It contains exactly the prediction vectors the model can produce on these training rows.

Suppose $\boldsymbol\beta^*$ satisfies the normal equations. Its training residual is $\mathbf e^*=\mathbf y-A\boldsymbol\beta^*$ and satisfies $A^{\mathsf T}\mathbf e^*=\mathbf 0$. Let $\mathbf h$ be any proposed change to the parameter column. The predictions move by $A\mathbf h$, a combination of the columns of $A$.

That movement is orthogonal to the fitted residual. To see this without a matrix shortcut, expand the dot product and exchange the order of the finite sums.

$$
\begin{aligned}
(\mathbf e^*)^{\mathsf T}A\mathbf h
&=\sum_{i=1}^n e_i^*\left(\sum_{j=1}^p A_{ij}h_j\right)\\
&=\sum_{j=1}^p h_j\left(\sum_{i=1}^n A_{ij}e_i^*\right)\\
&=\sum_{j=1}^p h_j(0)=0.
\end{aligned}
$$

The new residual is $\mathbf y-A(\boldsymbol\beta^*+\mathbf h)=\mathbf e^*-A\mathbf h$. Its squared length becomes

$$
\begin{aligned}
J(\boldsymbol\beta^*+\mathbf h)
&=\sum_i\big[e_i^*-(A\mathbf h)_i\big]^2\\
&=\sum_i(e_i^*)^2-2\sum_i e_i^*(A\mathbf h)_i+\sum_i(A\mathbf h)_i^2\\
&=J(\boldsymbol\beta^*)-2(0)+\|A\mathbf h\|^2\\
&=J(\boldsymbol\beta^*)+\|A\mathbf h\|^2.
\end{aligned}
$$

The added term cannot be negative. This proves global optimality. The closest prediction vector in the column space is called the **orthogonal projection** of $\mathbf y$ onto that space.

**Two kinds of uniqueness.** In what follows the zero vector has the size of the expression on the left, $n$ entries for $A\mathbf h$ and $p$ for $\mathbf h$. Another coefficient vector ties only if $A\mathbf h=\mathbf 0$. Such a change leaves all fitted training predictions unchanged. If the only way to obtain zero is $\mathbf h=\mathbf 0$, the columns are **linearly independent** and the coefficients are unique too.

The **rank** of a matrix is the largest number of linearly independent columns. With $p$ columns, rank $p$ is called **full column rank**. Example 4 will show how an extra parking column can fail this test.

<!-- page -->

### 5.8 How much does the line improve on predicting the mean?

A **baseline** is a reference rule we try to improve on. A natural baseline predicts the training mean $\bar y$ for every row. Its training SSE is $\sum_i(y_i-\bar y)^2=S_{yy}$. It is the best constant under squared error, as Section 5.1 shows by taking $w=0$.

For an OLS model with an intercept, split each centered label into two parts. One is the fitted change from the mean. The other is its residual.

$$
y_i-\bar y=(\hat y_i-\bar y)+(y_i-\hat y_i)=(\hat y_i-\bar y)+e_i.
$$

For the simple line the cross term disappears by both balance equations.

$$
\begin{aligned}
\sum_i(\hat y_i-\bar y)e_i
&=\sum_i(b^*+w^*x_i-\bar y)e_i\\
&=(b^*-\bar y)\sum_i e_i+w^*\sum_i x_ie_i\\
&=(b^*-\bar y)(0)+w^*(0)=0.
\end{aligned}
$$

Squaring and summing the two parts now gives

$$
\begin{aligned}
S_{yy}
&=\sum_i\big[(\hat y_i-\bar y)+e_i\big]^2\\
&=\sum_i(\hat y_i-\bar y)^2+2\sum_i(\hat y_i-\bar y)e_i+\sum_i e_i^2\\
&=\sum_i(\hat y_i-\bar y)^2+J^*.
\end{aligned}
$$

For $S_{yy}>0$, define the **coefficient of determination**, pronounced “R squared,” as the fraction of the baseline squared error removed by the fit.

$$
R^2=\frac{S_{yy}-J^*}{S_{yy}}
=1-\frac{J^*}{S_{yy}}.
$$

The identity above makes $0\le J^*\le S_{yy}$, so training $R^2$ lies between 0 and 1 for this fit. If all labels are identical, $S_{yy}=0$ and this ratio is undefined.

On new cases, the common test-set definition uses the test labels’ own mean in the denominator. The fixed model can lose to that reference, producing a negative test $R^2$. Computing a reference after predictions are frozen is a scoring operation. A deployed rule that wants a constant prediction before seeing new labels must use a value it already knows.

<!-- page -->

### 5.9 The probability connection

Why are averages so prominent in least squares? Take a single area $x$. Among apartments at that area, rents can differ. A **conditional distribution** gives the probabilities of different rents given the area. For a simple derivation suppose there are $m$ possible rents $r_1,\ldots,r_m$ with probabilities $p_1,\ldots,p_m$. These probabilities are nonnegative and add to 1.

The **conditional mean** $\mu$ (Greek mu) is the probability-weighted average at this area. The **expected squared error** $L(c)$ of a proposed answer $c$ is the probability-weighted cost.

$$
\mu=\sum_{j=1}^m p_jr_j,\qquad L(c)=\sum_{j=1}^m p_j(r_j-c)^2.
$$

Add and subtract $\mu$ inside the difference. Then expand the square.

$$
\begin{aligned}
L(c)&=\sum_jp_j\big[(r_j-\mu)+(\mu-c)\big]^2\\
&=\sum_jp_j(r_j-\mu)^2
+2(\mu-c)\sum_jp_j(r_j-\mu)
+(\mu-c)^2\sum_jp_j.
\end{aligned}
$$

The last sum is 1. The middle sum is zero because

$$
\sum_jp_j(r_j-\mu)=\sum_jp_jr_j-\mu\sum_jp_j
=\mu-\mu(1)=0.
$$

The first sum is $L(\mu)$, so $L(c)=L(\mu)+(\mu-c)^2$. The best single answer under expected squared error at that area is the conditional mean.

For example, if 50-square-meter rents are 800 or 1,000 with probabilities $0.6$ and $0.4$, then $\mu=0.6(800)+0.4(1000)=480+400=880$. Predicting 900 instead adds $(880-900)^2=400$ squared dollars to the expected cost.

### How this fits the straight line

At each area the best answer could be different. The conditional means might follow a curve. Choosing a straight line restricts all answers to share one slope and one intercept. Our calculations find the best line **on the training sample**. They do not prove the population means lie on a line or that a finite sample reveals them exactly.

Probability tells us which quantity squared error favors. Algebra solves the sample problem. Calculus tells us how to improve a guess. The next examples put those three statements to work.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — two leases and an exact fit

Two apartments measure 30 and 50 square meters. Their rents are 650 and 910 dollars. Fit a line and estimate rent for an area of 45 square meters.

**Step 1. Use the fact that we have two distinct inputs.** Try to make both residuals zero. If successful we cannot improve on the resulting cost, because squared errors are nonnegative.

$$
650=b+30w,\qquad 910=b+50w.
$$

Subtract the first equation from the second to eliminate $b$. The difference in area is nonzero, so we can divide by it.

$$
\begin{aligned}
910-650&=(b+50w)-(b+30w)\\
260&=(b-b)+(50-30)w\\
260&=20w\\
w&=260/20=13.
\end{aligned}
$$

**Step 2. Recover the intercept.** Substitute $w=13$ into the first lease equation.

$$
650=b+30(13)=b+390,\qquad b=650-390=260.
$$

Check the second lease. The prediction is $260+50(13)=260+650=910$. The total squared error is $0^2+0^2=0$.

**Step 3. Check using the general formula.** The means are $\bar x=(30+50)/2=40$ and $\bar y=(650+910)/2=780$. Centered areas are $-10,10$. Centered rents are $-130,130$.

$$
\begin{aligned}
S_{xx}&=(-10)^2+10^2=100+100=200,\\
S_{xy}&=(-10)(-130)+10(130)=1300+1300=2600,\\
w^*&=2600/200=13,\\
b^*&=780-13(40)=780-520=260.
\end{aligned}
$$

**Step 4. Predict.** At 45 square meters we obtain $260+13(45)=260+585=845$ dollars. A quick check starts at the 50-square-meter apartment and subtracts five area increments. We get $910-5(13)=910-65=845$ again.

Predicting inside the range of observed inputs is **interpolation**. Predicting beyond that range is **extrapolation**. Two points determine a line perfectly. They give us very little evidence about its accuracy elsewhere.

<!-- page -->

### Example 2 · Medium — fit all five leases

Return to the opening question. Treat the five apartments as the entire training set. We will predict the rent of a 55-square-meter apartment without choosing a favorite pair of leases.

**Step 1. Compute the two means.**

$$
\begin{aligned}
\bar x&=(30+40+50+60+70)/5=250/5=50,\\
\bar y&=(700+760+860+1000+1180)/5=4500/5=900.
\end{aligned}
$$

**Step 2. Center and multiply.** Subtract 50 from each area and 900 from each rent. For B, $u_i=40-50=-10$ and $v_i=760-900=-140$. Its contribution to $S_{xy}$ is $(-10)(-140)=1{,}400$.

| ID | $x_i$ | $y_i$ | $u_i$ | $v_i$ | $u_i^2$ | $u_iv_i$ | $v_i^2$ |
|:--|--:|--:|--:|--:|--:|--:|--:|
| A | 30 | 700 | −20 | −200 | 400 | 4,000 | 40,000 |
| B | 40 | 760 | −10 | −140 | 100 | 1,400 | 19,600 |
| C | 50 | 860 | 0 | −40 | 0 | 0 | 1,600 |
| D | 60 | 1,000 | 10 | 100 | 100 | 1,000 | 10,000 |
| E | 70 | 1,180 | 20 | 280 | 400 | 5,600 | 78,400 |
| Sum | 250 | 4,500 | 0 | 0 | 1,000 | 12,000 | 149,600 |

Both centered columns sum to zero, a helpful check before dividing.

**Step 3. Compute the parameters.**

$$
\begin{aligned}
w^*&=S_{xy}/S_{xx}=12000/1000=12,\\
b^*&=\bar y-w^*\bar x=900-12(50)=900-600=300,\\
\hat y&=300+12x.
\end{aligned}
$$

**Step 4. Answer the opening question.** For 55 square meters, the estimate is $300+12(55)=300+660=960$ dollars per month. Equivalently, move five square meters to the right of the point of means. The height rises from 900 to $900+5(12)=960$.

The slope equals Chapter 3’s chosen rate on this invented table. We fitted it using all five observed rents. We will see shortly that a different set of training rows produces a different slope.

<!-- page -->

### Example 2 continued · Does the cost really reach its minimum?

Keep the height at 900 when area is 50. The intercept must then be $b(w)=900-50w$. Apply the identity from Section 5.2.

$$
\begin{aligned}
J^*&=S_{yy}-S_{xy}^2/S_{xx}\\
&=149600-12000^2/1000\\
&=149600-144000000/1000\\
&=149600-144000=5600,\\
F(w)&=5600+1000(w-12)^2.
\end{aligned}
$$

The graph shows what happens if we tilt the line around its best height. A slope below 12 by two units costs just as much as one above 12 by two units.

![The squared-error sum as a function of slope is lowest at 12. Slopes 10 and 14 both give 9,600 when the intercept is adjusted.](figures/ch04-slope-cost.svg)

*Figure 4.2 · Each point on this curve represents a different line through the mean area and mean rent. The horizontal axis is a model parameter.*

| Slope $w$ | Best intercept $900-50w$ | Squared-error sum |
|--:|--:|--:|
| 10 | 400 | $5600+1000(-2)^2=9600$ |
| 12 | 300 | $5600+1000(0)^2=5600$ |
| 14 | 200 | $5600+1000(2)^2=9600$ |

**One tempting shortcut.** Draw the line joining the smallest and largest apartments. Its slope is $(1180-700)/(70-30)=480/40=12$. Its intercept is $700-12(30)=340$. The slope agrees, but the line is 40 dollars too high at the mean area. Its cost is $5600+5(40)^2=5600+8000=13600$. Honoring both endpoints exactly hurt the fit to the whole table.

<!-- page -->

### Example 2 continued · Audit the residuals

Produce each prediction before subtracting. For D, $300+12(60)=1{,}020$, so the residual is $1{,}000-1{,}020=-20$.

| ID | Observed | Predicted | $e_i$ | $e_i^2$ | $u_i e_i$ |
|:--|--:|--:|--:|--:|--:|
| A | 700 | 660 | 40 | 1,600 | −800 |
| B | 760 | 780 | −20 | 400 | 200 |
| C | 860 | 900 | −40 | 1,600 | 0 |
| D | 1,000 | 1,020 | −20 | 400 | −200 |
| E | 1,180 | 1,140 | 40 | 1,600 | 800 |
| Sum | 4,500 | 4,500 | 0 | 5,600 | 0 |

Both balance checks pass, and summing the five squared residuals reproduces the minimum found by algebra. We can recover the second check in its original coordinates because $x_i=u_i+\bar x$.

$$
\sum_i x_ie_i=\sum_i u_ie_i+\bar x\sum_i e_i=0+50(0)=0.
$$

**Compute four summaries.** The symbol $\approx$ means “approximately equal.” Here it marks rounded decimal values. MAE, the mean absolute error, averages the magnitudes of the misses.

$$
\begin{aligned}
\mathrm{MAE}&=(40+20+40+20+40)/5=160/5=32,\\
\mathrm{MSE}&=5600/5=1120,\\
\mathrm{RMSE}&=\sqrt{1120}\approx33.47,\\
R^2&=1-5600/149600\\
&=(149600-5600)/149600\\
&=144000/149600=180/187\approx0.9626.
\end{aligned}
$$

The line removed about 96.26 percent of the squared error of predicting 900 for every training apartment. That statement describes an improvement relative to a particular baseline on these five leases. It gives no probability that a future prediction will be correct.

> **Which measurement would you tell a tenant?** A mean absolute miss of 32 dollars is easy to interpret. The largest absolute miss in this table was 40 dollars. Neither number sets a ceiling for the error on a new apartment.

<!-- page -->

### Example 2 continued · A pattern a single score misses

A **residual plot** shows the signed errors against an input or a prediction. A zero line separates underestimates from overestimates. Put floor area on the horizontal axis and the five residuals on the vertical axis.

![Residuals of 40, minus 20, minus 40, minus 20 and 40 dollars reveal a U-shaped pattern across increasing floor areas.](figures/ch04-residuals.svg)

*Figure 4.3 · Look at the signs before reading the numbers. The fitted line runs below both ends of the data and above the middle.*

The mistakes balance perfectly and still have structure. A and E are underestimated by 40 each. B, C and D are overestimated by a total of $20+40+20=80$. Sliding the line up would help the two ends but hurt the middle. Tilting it to raise the right end would lower the left end.

### Can a new feature describe the shape?

Define $z=(x-50)/10$. In these units a step of 1 means ten square meters, and the average area becomes zero. Compute the square of $z$ and compare it with the residual.

| Area | 30 | 40 | 50 | 60 | 70 |
|:--|--:|--:|--:|--:|--:|
| $z$ | −2 | −1 | 0 | 1 | 2 |
| $z^2$ | 4 | 1 | 0 | 1 | 4 |
| Residual | 40 | −20 | −40 | −20 | 40 |

At $z^2=0$ the residual is $-40$. When $z^2$ rises by 1 the residual rises by 20. At $z^2=4$ the formula $-40+20z^2$ gives $-40+80=40$, matching both ends.

We chose the numbers to make this pattern easy to see. A curved model can reproduce all five training labels exactly. The mini project asks whether that observation helps us predict **other** apartments. Chapter 3 tells us why the five rows we used to notice the pattern cannot answer that question on their own.

<!-- page -->

### Example 3 · Medium — revisit the earlier training split

In Chapter 3 we fitted offsets on two apartments, A and B, with two leases each. These are the original four training records, separate from the five new examples above. Ignore parking for the moment and learn both slope and intercept.

| Listing | Area | Parking | Rent | Centered area | Centered rent |
|:--|--:|--:|--:|--:|--:|
| A1 | 40 | 0 | 780 | −10 | −170 |
| A2 | 40 | 0 | 820 | −10 | −130 |
| B1 | 60 | 1 | 1,080 | 10 | 130 |
| B2 | 60 | 1 | 1,120 | 10 | 170 |

**Step 1. Calculate the means.** We have $\bar x=(40+40+60+60)/4=200/4=50$ and $\bar y=(780+820+1080+1120)/4=3800/4=950$. Subtracting these values gives the last two columns above.

**Step 2. Form the sums and solve.**

$$
\begin{aligned}
S_{xx}&=100+100+100+100=400,\\
S_{xy}&=(-10)(-170)+(-10)(-130)+10(130)+10(170)\\
&=1700+1300+1300+1700=6000,\\
w^*&=6000/400=15,\\
b^*&=950-15(50)=950-750=200.
\end{aligned}
$$

**Step 3. Compare the training errors.** With the learned rate, the two fitted values are $200+15(40)=800$ and $200+15(60)=1100$. The four errors are $-20,20,-20,20$. Their squared sum is $4(20)^2=1600$.

With the old fixed rate of 12, the best shared offset was 350. The two fitted values were $350+12(40)=830$ and $350+12(60)=1070$. The residuals were $-50,-10,10,50$, giving $2500+100+100+2500=5200$.

The reduction is $5200-1600=3600$. Section 5.3 predicts exactly this reduction since the old line had the correct height at 50 but a slope three units away. The cost of that tilt was $400(12-15)^2=400(9)=3600$.

We changed the model after studying the earlier experiment. We are using its training rows to learn algebra. We will keep its original published test score attached to its original procedure.

<!-- page -->

### Example 4 · Hard — when a second feature cannot be separated

Restore the parking indicator $p$, with 1 for included and 0 otherwise. Call the parking weight $c$ and the area weight $w$. We want to fit

$$
\hat y=b+wx+cp.
$$

On the four training rows just used, all the 40-square-meter listings lack parking, and all the 60-square-meter listings have it. Therefore $x=40+20p$ on every training row. Substitute that identity.

$$
\begin{aligned}
\hat y&=b+w(40+20p)+cp\\
&=b+40w+20wp+cp\\
&=(b+40w)+(20w+c)p.
\end{aligned}
$$

The data determine the best no-parking prediction as $(780+820)/2=800$ and the best parking prediction as $(1080+1120)/2=1100$. To achieve them we need

$$
\begin{aligned}
b+40w&=800,\\
(b+40w)+(20w+c)&=1100.
\end{aligned}
$$

Replace the first bracket in the second line by 800, subtract 800 and solve both conditions in terms of $w$.

$$
b=800-40w,\qquad 20w+c=300,\qquad c=300-20w.
$$

Every choice of $w$ gives the same training predictions when paired with the corresponding $b$ and $c$. Here are three examples.

| Area weight $w$ | Intercept $b$ | Parking weight $c$ | Prediction at 50 without parking |
|--:|--:|--:|--:|
| 10 | 400 | 100 | $400+10(50)=900$ |
| 12 | 320 | 60 | $320+12(50)=920$ |
| 15 | 200 | 0 | $200+15(50)=950$ |

All three achieve training SSE of 1,600. The apartment at 50 without parking breaks the relationship $x=40+20p$. The fitted rules can disagree there even though all three reproduce the same two training means.

This exact dependence among input columns is called **perfect multicollinearity**. The design matrix has rank 2 with three columns. To see the dependence, subtract 40 times the ones column and 20 times the parking column from the area column. Every entry becomes zero. The ones and parking columns themselves are independent because parking takes both 0 and 1.

A solver can return a particular solution. It cannot supply missing comparisons between apartments of the same size with different parking arrangements. The next example adds those comparisons.

<!-- page -->

### Example 5 · Hard — estimate both effects from a balanced table

Suppose we obtain four different training apartments, one at each combination of area and parking. The table is **balanced** here because each size appears once with parking and once without.

| Apartment | Area $x$ | Parking $p$ | Rent $y$ |
|:--|--:|--:|--:|
| K | 40 | 0 | 790 |
| L | 40 | 1 | 850 |
| M | 60 | 0 | 1,010 |
| N | 60 | 1 | 1,110 |

Use $u=x-50$ for centered area and $v=p-0.5$ for centered parking. In this example $v$ refers to the second feature. Call the centered rent $r=y-940$, since the mean rent is $(790+850+1010+1110)/4=3760/4=940$.

| ID | $u$ | $v$ | $r$ | $uv$ | $ur$ | $vr$ |
|:--|--:|--:|--:|--:|--:|--:|
| K | −10 | −0.5 | −150 | 5 | 1,500 | 75 |
| L | −10 | 0.5 | −90 | −5 | 900 | −45 |
| M | 10 | −0.5 | 70 | −5 | 700 | −35 |
| N | 10 | 0.5 | 170 | 5 | 1,700 | 85 |
| Sum | 0 | 0 | 0 | 0 | 4,800 | 80 |

**Step 1. Use centered coordinates.** Write $\hat y=a+wu+cv$. The first normal equation requires residuals to sum to zero. Since $\sum u_i=\sum v_i=0$,

$$
0=\sum_i(y_i-a-wu_i-cv_i)=3760-4a,\qquad a=3760/4=940.
$$

**Step 2. Use orthogonality.** The residual in each row is now $r_i-wu_i-cv_i$. Set its dot product with each centered column to zero.

$$
\begin{aligned}
0&=\sum_i u_i(r_i-wu_i-cv_i)\\
&=\sum_i u_ir_i-w\sum_i u_i^2-c\sum_i u_iv_i\\
&=4800-w(4\times100)-c(0)=4800-400w,\\
0&=\sum_i v_i(r_i-wu_i-cv_i)\\
&=\sum_i v_ir_i-w\sum_i u_iv_i-c\sum_i v_i^2\\
&=80-w(0)-c(4\times0.25)=80-c.
\end{aligned}
$$

The equations separate because $\sum_i u_iv_i=0$. We obtain $w=4800/400=12$ and $c=80/1=80$.

<!-- page -->

### Example 5 continued · Translate back to the original units

**Step 3. Undo the centering.** Replace $u$ and $v$ by their definitions. Collect every constant into the original intercept.

$$
\begin{aligned}
\hat y&=940+12u+80v\\
&=940+12(x-50)+80(p-0.5)\\
&=940+12x-600+80p-40\\
&=(940-600-40)+12x+80p\\
&=300+12x+80p.
\end{aligned}
$$

At 50 square meters with parking the prediction is $300+600+80=980$ dollars, the calculator from Chapter 1. This time we have recovered its three numbers from four observations with no exact fit.

**Step 4. Check the residuals and all three balance conditions.**

| ID | Observed | Fitted value | Residual |
|:--|--:|--:|--:|
| K | 790 | $300+480=780$ | 10 |
| L | 850 | $300+480+80=860$ | −10 |
| M | 1,010 | $300+720=1020$ | −10 |
| N | 1,110 | $300+720+80=1100$ | 10 |

The constant, area and parking columns all have zero dot product with the residual vector.

$$
\begin{aligned}
\sum_i e_i&=10-10-10+10=0,\\
\sum_i x_ie_i&=40(10)+40(-10)+60(-10)+60(10)\\
&=400-400-600+600=0,\\
\sum_i p_ie_i&=0(10)+1(-10)+0(-10)+1(10)=0.
\end{aligned}
$$

By Section 5.7 this proves the fit minimizes the squared error. Its minimum SSE is $10^2+(-10)^2+(-10)^2+10^2=400$.

### A second way to read the parking weight

At 40 square meters the observed parking difference is $850-790=60$. At 60 it is $1110-1010=100$. The balanced design gives each comparison the same weight. Their average is $(60+100)/2=80$. Our rule assumes a common difference, so it compromises between the two.

The 80 dollars describes the fitted comparison at fixed area. Unrecorded differences between apartments could still affect rent. A comparison in an observational table alone cannot tell a landlord what adding a parking space would cause.

<!-- page -->

## 7. Python — derive it, implement it, check it

### 7.1 NumPy from scratch · Fit one feature

Run the Python blocks in Section 7 in order in one notebook or file. You need Python 3.10 or later, NumPy and PyTorch. In a fresh environment, `python -m pip install numpy torch` installs the libraries. The examples were tested with Python 3.12.14, NumPy 2.3.5 and PyTorch 2.16.0 on a CPU.

A NumPy **array** stores values in an ordered shape. Here both inputs should be one-dimensional arrays of the same length. The argument `dtype=np.float64` uses 64 binary digits to represent each number, allowing fractional values. A **finite** input is an number that has a defined value and is bounded in magnitude.

Start with the exact formula of Section 5.2. The operator `@` takes a dot product between one-dimensional arrays. Thus `u @ u` is $S_{xx}$ and `u @ v` is $S_{xy}$.

```python
import numpy as np

x = np.array([30, 40, 50, 60, 70], dtype=np.float64)
y = np.array([700, 760, 860, 1000, 1180], dtype=np.float64)

def fit_line_np(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or x.size < 2:
        raise ValueError("Need aligned vectors with at least two rows")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Inputs must be finite")
    if np.all(x == x[0]):
        raise ValueError("Constant input cannot identify a slope")
    mx, my = x.mean(), y.mean()
    u, v = x - mx, y - my
    w = (u @ v) / (u @ u)
    b = my - w * mx
    return b, w

b, w = fit_line_np(x, y)
np.testing.assert_allclose([b, w], [300, 12])
print(b, w, b + w * 55)
```

Expected output

```text
300.0 12.0 960.0
```

The numerical check `assert_allclose` raises an error if the answers differ by more than a small tolerance. A tolerance allows for rounding when a computer stores a fraction using finitely many binary digits. We compare with the hand calculation before asking a library solver for help.

<!-- page -->

### 7.2 NumPy · Audit the line

A useful check should fail for a wrong line. Start with the predictions and squared cost. Then check the two equations established by calculus. The function `np.abs` takes the absolute value of every entry. The function `np.sqrt` takes a square root.

```python
pred = b + w * x
assert pred.shape == y.shape
e = y - pred
sse = e @ e
mse = sse / y.size
rmse = np.sqrt(mse)
mae = np.abs(e).mean()
centered_y = y - y.mean()
baseline_sse = centered_y @ centered_y
if baseline_sse == 0:
    raise ValueError("R squared needs variation in the labels")
r2 = 1.0 - sse / baseline_sse

np.testing.assert_allclose(pred, [660, 780, 900, 1020, 1140])
np.testing.assert_allclose(e, [40, -20, -40, -20, 40])
np.testing.assert_allclose([e.sum(), x @ e], [0, 0], atol=1e-9)
np.testing.assert_allclose([sse, mse, mae], [5600, 1120, 32])
np.testing.assert_allclose(r2, 180 / 187)
print(e.tolist())
print(round(rmse, 2), round(r2, 4))
```

Expected output

```text
[40.0, -20.0, -40.0, -20.0, 40.0]
33.47 0.9626
```

The argument `atol=1e-9` permits an absolute difference of $10^{-9}$, one billionth, when testing against zero. Tolerances depend on the scale of the data. The values here suit these small teaching examples.

**A line that passes only one check.** The alternative intercept 400 and slope 10 also put the line through the means. Check whether both derivatives vanish.

```python
trial_e = y - (400.0 + 10.0 * x)
assert trial_e.sum() == 0
assert x @ trial_e == 2000
print(trial_e.tolist(), trial_e @ trial_e)
```

The output is `[0.0, -40.0, -40.0, 0.0, 80.0] 9600.0`. The residuals sum to zero but $\sum_i x_ie_i$ is 2,000. We found the best height for one tilt. The tilt still needs work.

<!-- page -->

### 7.3 NumPy · Extend the fit to two input columns

In Example 5 the centered features were orthogonal. We can also solve the general two-feature case by eliminating one unknown. This gives us an implementation that works when the features have a nonzero dot product.

Call the two centered feature columns $\mathbf u,\mathbf v$ and the centered label column $\mathbf r$. Their entries are the original values minus their respective sample means. Define five scalar dot products to make the equations readable.

$$
U=\mathbf u^{\mathsf T}\mathbf u,\quad
V=\mathbf v^{\mathsf T}\mathbf v,\quad
C=\mathbf u^{\mathsf T}\mathbf v,\quad
P=\mathbf u^{\mathsf T}\mathbf r,\quad
Q=\mathbf v^{\mathsf T}\mathbf r.
$$

The residual vector in centered coordinates is $\mathbf r-w\mathbf u-c\mathbf v$. Taking its dot product with each feature and setting both to zero gives

$$
\begin{aligned}
0&=P-Uw-Cc, & Uw+Cc&=P,\\
0&=Q-Cw-Vc, & Cw+Vc&=Q.
\end{aligned}
$$

Multiply the first equation by $V$ and the second by $C$. Subtract the second result from the first to remove $c$.

$$
\begin{aligned}
UVw+VCc&=VP,\\
C^2w+CVc&=CQ,\\
(UV-C^2)w+(VC-CV)c&=VP-CQ,\\
(UV-C^2)w&=VP-CQ.
\end{aligned}
$$

Now multiply the second original equation by $U$ and the first by $C$. Subtract to remove $w$.

$$
\begin{aligned}
UCw+UVc&=UQ,\\
CUw+C^2c&=CP,\\
(UC-CU)w+(UV-C^2)c&=UQ-CP,\\
(UV-C^2)c&=UQ-CP.
\end{aligned}
$$

Let $D=UV-C^2$, the **determinant** of this two-by-two coefficient matrix. When $D$ is nonzero we can divide and recover both weights. With $x$ and $p$ denoting the two original features, the intercept balance gives

$$
w=\frac{VP-CQ}{D},\qquad c=\frac{UQ-CP}{D},\qquad
b=\bar y-w\bar x-c\bar p.
$$

When $D=0$ these equations do not determine two separate weights. When $D$ is small relative to $UV$, subtracting two nearly equal products can lose precision. We will use the formula for an educational check and then compare it with a numerical solver.

<!-- page -->

### 7.4 NumPy · Run the two-feature calculation

Make a matrix with one row per apartment and columns for area and parking. The notation `X.mean(axis=0)` averages down the rows, returning one mean per column. Subtracting these two means from each row centers both features.

```python
X = np.array([[40, 0], [40, 1], [60, 0], [60, 1]], dtype=float)
rent = np.array([790, 850, 1010, 1110], dtype=float)

def fit_two_np(X, y):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 2 or y.shape != (len(X),):
        raise ValueError("Expected two columns and one label per row")
    if len(X) < 3 or not (np.isfinite(X).all() and np.isfinite(y).all()):
        raise ValueError("Need at least three finite rows")
    means = X.mean(axis=0)
    u, v = (X - means).T
    r = y - y.mean()
    U, V, C = u @ u, v @ v, u @ v
    P, Q = u @ r, v @ r
    D = U * V - C * C
    if D <= 1e-12 * U * V:
        raise ValueError("Features are dependent or nearly so")
    weights = np.array([(V * P - C * Q) / D, (U * Q - C * P) / D])
    return np.r_[y.mean() - means @ weights, weights]

coef = fit_two_np(X, rent)
np.testing.assert_allclose(coef, [300, 12, 80])
print(coef.tolist())
```

The function returns `[300.0, 12.0, 80.0]`. The expression `np.r_` joins the intercept and the two weights into one array. The cutoff in the check is a conservative teaching choice for this formula. It compares the determinant with the size of $UV$. It is not a general test of numerical accuracy.

**Check that failure is visible.** Use the dependent columns from Example 4. If the function silently returns coefficients, fail the test.

```python
linked = np.array([[40, 0], [40, 0], [60, 1], [60, 1]], float)
old_y = np.array([780, 820, 1080, 1120], float)
try:
    fit_two_np(linked, old_y)
except ValueError as err:
    assert "dependent" in str(err)
else:
    raise AssertionError("The two effects cannot be separated")
```

<!-- page -->

### 7.5 NumPy · Compare against a numerical solver

A **least-squares solver** computes parameters that minimize squared error. The function `np.linalg.lstsq` accepts the design matrix and labels directly. Give it the original columns, including the intercept column. The function `np.column_stack` places arrays next to one another as columns, and `np.ones` creates the constant input.

```python
def design_np(X):
    return np.column_stack((np.ones(len(X)), X))

A = design_np(X)
solution, _, rank, _ = np.linalg.lstsq(A, rent, rcond=None)
assert rank == A.shape[1] == 3
np.testing.assert_allclose(solution, coef, atol=1e-9)
fitted = A @ solution
np.testing.assert_allclose(fitted, [780, 860, 1020, 1100])
np.testing.assert_allclose(A.T @ (rent - fitted), 0, atol=1e-8)

A_old = design_np(linked)
other, _, old_rank, _ = np.linalg.lstsq(A_old, old_y, rcond=None)
assert old_rank == 2
np.testing.assert_allclose(A_old @ other, [800, 800, 1100, 1100])
print(rank, old_rank)
```

The output is `3 2`. The four returned objects include the solution and the estimated numerical rank. We use `_` as a name for results we do not need. The argument `rcond=None` asks NumPy to use its default rule for deciding which directions are too small to distinguish numerically.

For the dependent design the solver returns one minimizing vector, choosing the one of smallest Euclidean length when there are many. We check the training predictions and rank. Testing those coefficients against the particular choice $[320,12,60]$ would impose an unjustified preference.

### Why solve with the original matrix?

The normal equations are excellent for deriving and checking a solution. Forming $A^{\mathsf T}A$ in a program squares the relative scale differences between directions in the input. Imagine two independent, perpendicular columns of lengths 1 and 1,000. Their dot products with themselves are 1 and 1,000,000. The original length ratio was 1,000. The diagonal entries of the resulting square matrix differ by a factor of a million.

With poorly separated inputs, numerical rounding can obscure important differences. For general data, pass $A$ directly to a least-squares routine. There is no need to form a matrix inverse. Keep the hand formulas as transparent checks on small problems.

<!-- page -->

### 7.6 PyTorch from scratch · Fit the same line

A **tensor** is PyTorch’s container for numerical data. Use `torch.float64` to retain the numerical precision of the NumPy calculations. This first fit starts directly from the five leases and uses no NumPy result to choose a parameter.

```python
import torch

dtype = torch.float64
tx = torch.tensor([30, 40, 50, 60, 70], dtype=dtype)
ty = torch.tensor([700, 760, 860, 1000, 1180], dtype=dtype)

def fit_line_torch(x, y):
    if x.ndim != 1 or x.shape != y.shape or x.numel() < 2:
        raise ValueError("Need aligned vectors with at least two rows")
    if not (torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("Inputs must be finite")
    if torch.all(x == x[0]):
        raise ValueError("Constant input cannot identify a slope")
    mx, my = x.mean(), y.mean()
    u, v = x - mx, y - my
    slope = torch.dot(u, v) / torch.dot(u, u)
    return my - slope * mx, slope

tb, tw = fit_line_torch(tx, ty)
t_pred = tb + tw * tx
t_error = ty - t_pred
t_sse = t_error.square().sum()
t_rmse = t_error.square().mean().sqrt()
torch.testing.assert_close(t_pred, torch.from_numpy(pred))
torch.testing.assert_close(t_error, torch.from_numpy(e))
assert t_sse.item() == sse == 5600
print(tb.item(), tw.item(), round(t_rmse.item(), 2))
```

Expected output

```text
300.0 12.0 33.47
```

The method `numel()` counts tensor entries. The function `torch.dot` multiplies matching entries and sums them. The method `item()` takes one number out of a one-element tensor. The conversion `torch.from_numpy` is used here only to compare against the earlier predictions and residuals.

**Read the computation as a sequence of shapes.** Both inputs and both centered vectors have shape `(5,)`. Each dot product produces one number. The slope and intercept are scalar tensors. Multiplying the slope by five inputs and adding the intercept returns five predictions. A five-by-five result would indicate a shape error.

<!-- page -->

### 7.7 PyTorch · Two features and a rank check

Repeat the elimination from Section 7.3 using tensor operations. Here we use the same four balanced rows as before. The method `unbind(dim=1)` separates the two feature columns into one-dimensional tensors. The function `torch.stack` collects scalar results into a vector.

```python
tX = torch.tensor([[40, 0], [40, 1], [60, 0], [60, 1]], dtype=dtype)
t_rent = torch.tensor([790, 850, 1010, 1110], dtype=dtype)

def fit_two_torch(X, y):
    if X.ndim != 2 or X.shape[1] != 2 or y.shape != (len(X),):
        raise ValueError("Expected two columns and one label per row")
    if len(X) < 3 or not (X.isfinite().all() and y.isfinite().all()):
        raise ValueError("Need at least three finite rows")
    means = X.mean(dim=0)
    u, v = (X - means).unbind(dim=1)
    r = y - y.mean()
    U, V, C = u @ u, v @ v, u @ v
    P, Q = u @ r, v @ r
    D = U * V - C.square()
    if D <= 1e-12 * U * V:
        raise ValueError("Features are dependent or nearly so")
    weights = torch.stack([(V * P - C * Q) / D, (U * Q - C * P) / D])
    intercept = y.mean() - means @ weights
    return torch.cat([intercept.reshape(1), weights])

t_coef = fit_two_torch(tX, t_rent)
tA = torch.column_stack((torch.ones(len(tX), dtype=dtype), tX))
result = torch.linalg.lstsq(tA, t_rent, driver="gelsd")
assert result.rank.item() == 3
torch.testing.assert_close(result.solution, t_coef)
torch.testing.assert_close(t_coef, torch.from_numpy(coef))
print(t_coef.tolist())
```

The result is `[300.0, 12.0, 80.0]`. The method `reshape(1)` changes the scalar intercept into a length-one vector. The function `torch.cat` joins it to the two weights.

The argument `driver="gelsd"` chooses a CPU algorithm that can report numerical rank. The examples here run on the CPU. If a solver returns a plausible-looking answer for columns that are actually dependent, inspect the rank and how the data were collected before interpreting individual coefficients.

<!-- page -->

### 7.8 PyTorch · Ask the computer to differentiate

**Automatic differentiation** calculates derivatives by following the arithmetic used to compute an output. PyTorch’s facility for this is called **autograd**. Use `requires_grad=True` to track operations involving the parameter tensor. The method `backward()` computes derivatives of a scalar result, and `.grad` stores them for our starting parameters.

We will evaluate the gradient of **SSE**, with the intercept first. A fresh tensor in each call keeps old gradient values from accumulating.

```python
def check_gradient(b0, w0):
    theta = torch.tensor([b0, w0], dtype=dtype, requires_grad=True)
    prediction = theta[0] + theta[1] * tx
    errors = ty - prediction
    cost = errors.square().sum()
    cost.backward()
    with torch.no_grad():
        manual = -2 * torch.stack([errors.sum(), tx @ errors])
        torch.testing.assert_close(theta.grad, manual)
    return cost.item(), theta.grad.tolist()

print(check_gradient(400, 10))
print(check_gradient(300, 12))
```

Expected output

```text
(9600.0, [0.0, -4000.0])
(5600.0, [0.0, 0.0])
```

At the first line the five residuals are $0,-40,-40,0,80$. Their sum is zero. The area-weighted sum is

$$
\begin{aligned}
\sum_i x_ie_i
&=30(0)+40(-40)+50(-40)+60(0)+70(80)\\
&=0-1600-2000+0+5600=2000.
\end{aligned}
$$

The two partial derivatives are therefore $-2(0)=0$ and $-2(2000)=-4000$. A small increase in slope at fixed intercept will initially reduce cost. At the fitted line both partial derivatives vanish.

**Can we increase the slope by 2 while leaving the intercept at 400?** That gives the correct slope but the wrong height. The height at area 50 becomes $400+12(50)=1000$, which is 100 too high. The identity from Section 5.3 gives $5600+5(100)^2=55600$. A derivative describes a local change. A large jump can overshoot, a problem Chapter 5 will tackle directly.

<!-- page -->

## 8. Common mistakes

### Changing the mathematical problem

**Forcing the line through the origin.** Leaving the column of ones out of a solver requires the prediction at zero area to be zero. A model $wx$ may be sensible for some physical measurements. For rent it imposes a strong restriction that can change the slope throughout the observed range. Exercise 6 derives the restricted fit.

**Measuring the wrong distance.** The ordinary least-squares rule here minimizes vertical squared gaps at the recorded inputs. If both coordinates have substantial measurement error, a different statistical model may be appropriate. Drawing the shortest segment to the line silently changes what we penalize.

**Treating the intercept as an observed rent.** We have no zero-area leases. On the five-row fit the intercept of 300 sets the position of the line. The same information can be written as $900+12(x-50)$. The 900 is now a prediction at an area actually present in the training table.

### Confusing a good score with a good explanation

**Reading a causal claim into a slope.** In Example 4 a fitted rate of 15 dollars per square meter absorbs every difference between two properties. We could fit those same training rows with a lower area rate and a separate parking weight. A fitted association does not establish what changing the property would do.

**Checking only the total loss.** A high training $R^2$ can coexist with systematic underestimation at both ends. Plot residuals against the input, check errors in groups that matter to users, and evaluate on genuinely new cases.

**Ignoring unusual inputs.** A point far from the mean area contributes through both $u_i^2$ and $u_iv_i$. A small rent revision there can move the fitted slope appreciably. Check the record and report sensitivity. Deleting a genuine observation merely because it hurts the score changes the population you are studying.

### Debugging numerical code

**Mixing shapes.** In NumPy and PyTorch, subtracting a prediction column of shape `(n, 1)` from a label vector of shape `(n,)` can create all $n^2$ pairwise differences. Check shapes before computing loss.

**Assuming every returned coefficient is reliable.** If all areas are equal, the simple slope cannot be identified. Nearly equal inputs can also produce a very unstable slope. Inspect spread and rank before interpreting the weights. Use a solver on the original design matrix when the inputs are difficult.

**Comparing gradients of different costs.** A program computing MSE divides SSE by $n$. Its partial derivatives are also divided by $n$. If the two gradients differ by a factor of the sample count, check which cost each implementation actually computed.

<!-- page -->

## 9. Ten exercises

Work on paper before checking the [full solutions](#solutions-to-the-ten-exercises) after the mini project. Give units when the problem supplies them. Keep fractions exact until the last step. Use observed minus predicted for every residual.

### Easy · Read and fit a line

**1. Interpret a slope.** A delivery service predicts the trip duration in minutes from the route length $x$ in kilometers using $\hat y=8+2.5x$. Interpret both coefficients. Predict the duration of a 12-kilometer trip. It takes 41 minutes. Compute the residual and squared error. What changes in the prediction if the route grows by 3 kilometers?

**2. Three points that disagree.** Fit an intercept and slope to $x=[1,2,3]$ and $y=[2,5,5]$. Compute both means, $S_{xx}$, $S_{xy}$, the fitted values, residuals, SSE and training $R^2$. Check both balance equations.

**3. Can the slope be learned?** Three apartments all have area 45 and rents of 760, 820 and 880. State what happens to the slope formula. Give two distinct minimizing lines, compute their shared SSE, and compare their predictions at 55. Name an extra observation that would let you estimate a unique slope.

### Medium · Transfer the calculation

**4. Historical stopping distances.** Use the first four records from the cars example in Section 1. The pairs (speed in miles per hour, stopping distance in feet) are $(4,2),(4,10),(7,4),(7,22)$. Derive the best-fitting line, its four residuals and its SSE. Predict at speed 6. What does the fitted intercept say about using the line at zero speed?

**5. Change area units and the reference point.** The five-apartment fit is $\hat y=300+12x$. An analyst measures area in units of ten square meters *above 50*, using $z=(x-50)/10$. Rewrite the fit in terms of $z$. Interpret the new intercept and slope. Verify that both representations give the same answer at 65 square meters. What changes in the residual plot if you use $z$ on the horizontal axis?

**6. Force the line through the origin.** A device reports $y=[3,5,7]$ at settings $x=[1,2,3]$. Derive the minimizing slope for a model constrained to $\hat y=wx$ by completing a square. Fit it and find its SSE. Then allow an intercept and compare. Which balance check fails for the constrained line?

<!-- page -->

### Medium continued · Read a score carefully

**7. A negative test score.** A frozen model predicts $[950,1050,1150]$ on three new apartments with labels $[900,1000,1100]$. Compute test SSE, MAE and $R^2$ using the test mean as the reference. Now suppose the model predicts each rent 100 dollars too high instead. Recompute the three scores. Why is the second $R^2$ possible even though training OLS with an intercept gives a nonnegative $R^2$ when the labels vary?

### Hard · Derive and investigate

**8. Which lease has more influence?** Return to the five apartments in Example 2. Keep every area fixed and increase just one recorded rent, $y_k$, by an amount $\delta$ (Greek delta).

1. Show that the change in $\bar y$ is $\delta/n$.
2. Use $\sum_i u_i=0$ to show that $S_{xy}=\sum_i u_i y_i$. Deduce how $S_{xy}$ and the fitted slope change when only $y_k$ changes.
3. Derive the change in the intercept and in a prediction at an arbitrary area $x_0$.
4. Apply your result to a 100-dollar increase at area 50 and, separately, at area 70. Compare the changes in slope and in the prediction at area 60. Verify by refitting in NumPy.

**9. Two features that move together.** Let the model be $\hat y=b+wx+cp$. Fit these four training rows.

| $x$ | $p$ | $y$ |
|--:|--:|--:|
| 1 | 0 | 5 |
| 2 | 0 | 7 |
| 3 | 1 | 12 |
| 4 | 1 | 14 |

Find the three means, center the columns, and compute $U,V,C,P,Q$ as defined in Section 7.3. Show that the centered input columns have a nonzero dot product yet still determine unique weights. Solve for all three coefficients and verify the predictions. Compare with the slope obtained by ignoring $p$.

**10. How large a step is safe?** Keep the line pinned at the mean point of Example 2. Its cost is $F(w)=5600+1000(w-12)^2$. A proposed update uses $w_{\rm new}=w-\eta F'(w)$, where $\eta$ (Greek eta) is a positive number controlling the step size. Derive $F'(w)$ from a small change in $w$. Starting away from the minimum, find the range of $\eta$ that strictly reduces the cost. Which value reaches the minimum in one step? Explain why this answer cannot be copied unaltered to a problem in which the intercept stays fixed.

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**The question.** Given $n$ observed pairs $(x_i,y_i)$, which line gives the smallest sum of squared vertical errors? Keep the input fixed when comparing a label with its estimate.

$$
\hat y_i=b+wx_i,\qquad e_i=y_i-\hat y_i,\qquad J(b,w)=\sum_i e_i^2.
$$

**The recipe.** Average the columns, center each one, form the two sums and recover the intercept. The slope is identifiable when at least two input values differ.

$$
\begin{aligned}
u_i&=x_i-\bar x,& v_i&=y_i-\bar y,\\
S_{xx}&=\sum_i u_i^2,& S_{xy}&=\sum_i u_iv_i,\\
w^*&=S_{xy}/S_{xx},& b^*&=\bar y-w^*\bar x.
\end{aligned}
$$

**Why it works.** Every line pays two nonnegative charges beyond the minimum. One is for the wrong tilt and the other for the wrong height at the mean area.

$$
J(b,w)-J^*=S_{xx}(w-w^*)^2+n(b+w\bar x-\bar y)^2.
$$

**Check the fit.** With an intercept the training residuals sum to zero and have zero dot product with each input column. These are the two zero-gradient conditions for one feature.

$$
\frac{\partial J}{\partial b}=-2\sum_i e_i,\qquad
\frac{\partial J}{\partial w}=-2\sum_i x_ie_i.
$$

**Several features.** Include one constant column in the design matrix $A$. The fitted residual $\mathbf e=\mathbf y-A\boldsymbol\beta$ satisfies $A^{\mathsf T}\mathbf e=\mathbf 0$. Use a least-squares solver on $A$ and check rank. Dependent columns can give identical training predictions with different coefficients.

**Read the evidence.** RMSE is $\sqrt{J/n}$ in target units. With varying labels, $R^2=1-J/\sum_i(y_i-\bar y)^2$ compares the squared error with a mean baseline. Neither measure can tell you which apartments the model consistently misses. Check a residual plot and evaluate on new cases.

> **The five-lease result.** The line $300+12x$ predicts 960 dollars at 55 square meters. The residuals $40,-20,-40,-20,40$ balance perfectly. The two positive ends and negative middle suggest a curve worth testing on fresh records.

<!-- page -->

### Mini project · Should the housing office allow a curve?

**Time budget** · About 30 minutes in the Section 7 notebook. All records are synthetic. Each row represents a different apartment in the same neighborhood.

A colleague notices the pattern in Figure 4.3 and proposes adding the square of the centered area. Your job is to compare the existing line and the proposed curve using the evaluation protocol from Chapter 3.

### Decide before opening the test answers

Let $z=(x-50)/10$ measure the number of ten-square-meter steps above 50. The constants are fixed using the training setup. Keep the same transformation for every later row.

- **Line.** Fit $a+dz$ with one intercept $a$ and one weight $d$.
- **Quadratic.** Fit $a+dz+qz^2$ with an additional weight $q$ on the squared input. A function whose highest nonzero power is 2 is called a quadratic.

The two candidates have their own fitted values of $a$ and $d$. Fit by least squares on the five training apartments. Select by validation MAE. In a tie choose the line. Keep the selected model’s training coefficients unchanged. Use test labels only after this decision.

| Role | Floor areas in square meters | Monthly rents in dollars |
|:--|:--|:--|
| Training | 30, 40, 50, 60, 70 | 700, 760, 860, 1,000, 1,180 |
| Validation | 35, 55, 65 | 735, 910, 1,090 |
| Test | 45, 58, 75 | Reveal on the scoring page |

### Your task

1. Express the training line in units of $z$. Use the residual pattern in Example 2 to propose a quadratic. Show that this curve reproduces every training label.
2. Use the NumPy functions from Section 7 to fit both candidates from scratch. Verify the coefficients in PyTorch. Explain why the quadratic still counts as linear regression in its parameters.
3. Compute each validation prediction on paper. Compare the two MAEs and lock the winner. Write down the test predictions before looking at their labels.
4. Identify any test area outside the training range. Compute the chosen rule’s overall test MAE and report the absolute miss for that outside case separately.
5. Give the housing office a recommendation that distinguishes the evidence for interpolation from the evidence for extrapolation. Suggest one useful next data collection step.

**Deliverable.** Turn in a table of validation calculations, the three frozen predictions, the final assessment and a short note. Keep the outside case in the overall result, however large its error turns out to be.

<!-- page -->

### Mini project · Fit and verify the two candidates

Run this block after Section 7. The original training arrays `x` and `y` still contain the five apartments. The helper `curve_inputs` constructs the two feature columns in a fixed order.

```python
def scaled(area):
    return (area - 50.0) / 10.0

def curve_inputs(area):
    z = scaled(area)
    return np.column_stack((z, z ** 2))

line = np.array(fit_line_np(scaled(x), y))
curve = fit_two_np(curve_inputs(x), y)
np.testing.assert_allclose(line, [900, 120])
np.testing.assert_allclose(curve, [860, 120, 20])

def estimate(area, params):
    if len(params) == 2:
        return params[0] + params[1] * scaled(area)
    return design_np(curve_inputs(area)) @ params

np.testing.assert_allclose(estimate(x, curve), y)
z_train = (tx - 50.0) / 10.0
t_line = torch.stack(fit_line_torch(z_train, ty))
t_features = torch.column_stack((z_train, z_train.square()))
t_curve = fit_two_torch(t_features, ty)
torch.testing.assert_close(t_line, torch.from_numpy(line))
torch.testing.assert_close(t_curve, torch.from_numpy(curve))
print(line.tolist(), curve.tolist())
```

Expected output

```text
[900.0, 120.0] [860.0, 120.0, 20.0]
```

**Explain the coefficients without a solver.** From $z=(x-50)/10$, multiplying by 10 gives $10z=x-50$ and adding 50 gives $x=50+10z$. Substitute into the original line.

$$
300+12x=300+12(50+10z)=300+600+120z=900+120z.
$$

Example 2 found the signed training residual $-40+20z^2$. A label equals its prediction plus its residual. Adding that pattern gives

$$
(900+120z)+(-40+20z^2)=860+120z+20z^2.
$$

For $z=-2,-1,0,1,2$ the five outputs are $700,760,860,1000,1180$. The cost is zero, its smallest possible value. Each parameter still multiplies one known column, either 1, $z$ or $z^2$. The curvature comes from how the features were constructed.

<!-- page -->

### Mini project · Choose, then freeze

For area 35 the scaled input is $(35-50)/10=-15/10=-1.5$. The line gives $900+120(-1.5)=900-180=720$. The quadratic gives $860-180+20(2.25)=680+45=725$. Continue for the other two rows.

| Area | $z$ | Observed | Line | Curve | Line miss | Curve miss |
|--:|--:|--:|--:|--:|--:|--:|
| 35 | −1.5 | 735 | 720 | 725 | 15 | 10 |
| 55 | 0.5 | 910 | 960 | 925 | 50 | 15 |
| 65 | 1.5 | 1,090 | 1,080 | 1,085 | 10 | 5 |

The last two columns contain absolute errors in monthly dollars. The line’s validation MAE is $(15+50+10)/3=75/3=25$. The curve’s is $(10+15+5)/3=30/3=10$. Select the quadratic and keep its coefficients fixed.

```python
val_x = np.array([35, 55, 65], float)
val_y = np.array([735, 910, 1090], float)
candidates = [line, curve]
val_predictions = np.stack([estimate(val_x, c) for c in candidates])
val_losses = np.abs(val_y[None, :] - val_predictions)
scores = val_losses.mean(axis=1)
np.testing.assert_allclose(scores, [25, 10])
chosen_index = int(scores.argmin())
locked = candidates[chosen_index].copy()

test_x = np.array([45, 58, 75], float)
frozen_predictions = estimate(test_x, locked)
outside = (test_x < x.min()) | (test_x > x.max())
assert outside.tolist() == [False, False, True]
print(scores.tolist(), chosen_index)
print(frozen_predictions.round(2).tolist())
```

Expected output

```text
[25.0, 10.0] 1
[805.0, 968.8, 1285.0]
```

The function `argmin` returns the first smallest entry. We listed the line first so it would win a tie. The symbol `|` between the two conditions means “or” for corresponding array entries. It flags any area smaller than 30 or larger than 70.

For 75 square meters, $z=(75-50)/10=2.5$. The extrapolated value is $860+120(2.5)+20(2.5)^2=860+300+125=1285$. Record this number before turning to the final labels.

<!-- page -->

### Mini project · Reveal the test answers

The three signed rents were 830, 975 and 1,180 dollars. We can now score the rule chosen on validation.

| Area | Prediction | Label | Residual | Absolute error |
|--:|--:|--:|--:|--:|
| 45 | 805 | 830 | $830-805=25$ | 25 |
| 58 | 968.8 | 975 | $975-968.8=6.2$ | 6.2 |
| 75 | 1,285 | 1,180 | $1180-1285=-105$ | 105 |

The total absolute error is $25+6.2+105=136.2$ dollars. Dividing by all three test cases gives $136.2/3=45.4$ dollars. The two cases inside the training range have average absolute error $(25+6.2)/2=31.2/2=15.6$ dollars. The one case outside has error 105 dollars.

```python
test_y = np.array([830, 975, 1180], float)
assert frozen_predictions.shape == test_y.shape
misses = np.abs(test_y - frozen_predictions)
np.testing.assert_allclose(misses, [25, 6.2, 105])
np.testing.assert_allclose(misses.mean(), 45.4)
np.testing.assert_allclose(misses[~outside].mean(), 15.6)

tz = (torch.from_numpy(test_x) - 50.0) / 10.0
columns = [torch.ones_like(tz), tz]
if chosen_index == 1:
    columns.append(tz.square())
features = torch.column_stack(columns)
t_locked = [t_line, t_curve][chosen_index].clone()
t_final = features @ t_locked
torch.testing.assert_close(t_final, torch.from_numpy(frozen_predictions))
t_mae = (torch.from_numpy(test_y) - t_final).abs().mean()
np.testing.assert_allclose(t_mae.item(), misses.mean())
print(round(t_mae.item(), 2))
```

The output is `45.4`. The expression `~outside` reverses the true and false entries of the range check. That extra breakdown helps interpret the overall number. It leaves the overall score unchanged.

> **Sample note to the housing office.** The quadratic reduced validation MAE from 25 dollars to 10. On three new leases it missed by 45.40 dollars per month on average. Two apartments inside the training range averaged a 15.60-dollar miss. The one larger apartment was overestimated by 105 dollars. I would collect more leases above 70 square meters before relying on this curve for larger units.

That one miss warrants investigation. It cannot establish why the lease was different. If the office now changes the curve or adds features after studying this apartment, the next assessment will need fresh examples.

<!-- page -->

## Solutions to the ten exercises

### 1. Interpret a slope

The intercept of 8 is the predicted number of minutes when the route length is zero. It could account for fixed preparation time. The line alone cannot tell us which tasks take those minutes. The slope of 2.5 says each additional kilometer adds 2.5 minutes to the predicted duration.

For $x=12$, substitute into the equation and compare with the recorded trip.

$$
\begin{aligned}
\hat y&=8+2.5(12)=8+30=38\text{ minutes},\\
e&=41-38=3\text{ minutes},\\
e^2&=3^2=9\text{ square minutes}.
\end{aligned}
$$

The estimate was three minutes low. Adding three kilometers raises the prediction by $2.5(3)=7.5$ minutes. At 15 kilometers the prediction becomes $38+7.5=45.5$ minutes. Direct substitution gives $8+2.5(15)=8+37.5=45.5$.

### 2. Three points that disagree

The means are $\bar x=(1+2+3)/3=2$ and $\bar y=(2+5+5)/3=4$. Centered inputs are $[-1,0,1]$ and centered labels are $[-2,1,1]$. Therefore

$$
\begin{aligned}
S_{xx}&=(-1)^2+0^2+1^2=2,\\
S_{xy}&=(-1)(-2)+0(1)+1(1)=3,\\
w^*&=3/2=1.5,\qquad b^*=4-1.5(2)=1.
\end{aligned}
$$

The fitted line gives $1+1.5(1)=2.5$, $1+1.5(2)=4$ and $1+1.5(3)=5.5$. Subtract from the observed labels to get $[2-2.5,5-4,5-5.5]=[-0.5,1,-0.5]$.

$$
\begin{aligned}
J^*&=(-0.5)^2+1^2+(-0.5)^2=0.25+1+0.25=1.5,\\
S_{yy}&=(-2)^2+1^2+1^2=6,\\
R^2&=1-1.5/6=1-0.25=0.75.
\end{aligned}
$$

The constant-column check is $-0.5+1-0.5=0$. The input-column check is $1(-0.5)+2(1)+3(-0.5)=-0.5+2-1.5=0$. Both balances hold.

<!-- page -->

### 3. Can the slope be learned?

Every area equals $\bar x=45$. Each centered input is zero, giving $S_{xx}=0$ and $S_{xy}=0$. Their ratio $0/0$ is undefined. The mean rent is $(760+820+880)/3=2460/3=820$.

The best value at 45 is 820, so $b+45w=820$ or $b=820-45w$. Pick two slopes and recover their intercepts.

| Slope | Intercept | Prediction at 45 | Prediction at 55 |
|--:|--:|--:|--:|
| 0 | $820-45(0)=820$ | 820 | 820 |
| 10 | $820-45(10)=370$ | $370+450=820$ | $370+550=920$ |

For both lines the residuals are $[-60,0,60]$ and the squared-error sum is $3600+0+3600=7200$. A single additional apartment at any different area gives positive $S_{xx}$. For instance, a 55-square-meter lease at 920 would select the second line. That line preserves the best possible fit at 45 and fits the new lease exactly.

### 4. Historical stopping distances

The means are $\bar x=(4+4+7+7)/4=22/4=5.5$ miles per hour and $\bar y=(2+10+4+22)/4=38/4=9.5$ feet. Subtract to obtain centered speeds $[-1.5,-1.5,1.5,1.5]$ and centered distances $[-7.5,0.5,-5.5,12.5]$.

$$
\begin{aligned}
S_{xx}&=4(1.5^2)=4(2.25)=9,\\
S_{xy}&=(-1.5)(-7.5)+(-1.5)(0.5)+1.5(-5.5)+1.5(12.5)\\
&=11.25-0.75-8.25+18.75=21,\\
w^*&=21/9=7/3,\\
b^*&=19/2-(7/3)(11/2)=57/6-77/6=-20/6=-10/3.
\end{aligned}
$$

At speed 4 the prediction is $(-10+28)/3=6$ feet. At speed 7 it is $(-10+49)/3=13$ feet. The residuals are $[2-6,10-6,4-13,22-13]=[-4,4,-9,9]$. The SSE is $16+16+81+81=194$ square feet.

At speed 6 the prediction is $(-10+42)/3=32/3$ feet, about 10.67. At zero speed the model gives a negative stopping distance. The four observations cover speeds from 4 to 7. Extending this teaching line to zero makes a physically impossible prediction.

<!-- page -->

### 5. Change area units and the reference point

Solve the feature definition for the old area, then substitute into the line.

$$
\begin{aligned}
z&=(x-50)/10,\\
10z&=x-50,\\
x&=50+10z,\\
\hat y&=300+12(50+10z)\\
&=300+600+120z=900+120z.
\end{aligned}
$$

The new intercept of 900 is the predicted monthly rent at 50 square meters. Increasing $z$ by 1 means increasing area by 10 square meters, so the new slope is 120 dollars per ten square meters. At 65 square meters, $z=(65-50)/10=1.5$.

$$
300+12(65)=300+780=1080,\qquad
900+120(1.5)=900+180=1080.
$$

Every prediction and every residual remains unchanged. The residual plot’s horizontal axis is shifted and rescaled. The center formerly at 50 now appears at 0, and the five positions become $-2,-1,0,1,2$. The U-shaped pattern remains visible.

### 6. Force the line through the origin

Set $b=0$. Let $A_0=\sum_i x_i^2$, $B_0=\sum_i x_iy_i$ and $C_0=\sum_i y_i^2$. These sums use the original inputs and labels, with no centering. Assume $A_0>0$.

$$
\begin{aligned}
J(0,w)&=\sum_i(y_i-wx_i)^2\\
&=\sum_i(y_i^2-2wx_iy_i+w^2x_i^2)\\
&=C_0-2wB_0+w^2A_0\\
&=C_0+A_0\left(w^2-2w\frac{B_0}{A_0}\right)\\
&=C_0+A_0\left[w^2-2w\frac{B_0}{A_0}
+\frac{B_0^2}{A_0^2}-\frac{B_0^2}{A_0^2}\right]\\
&=C_0-\frac{B_0^2}{A_0}
+A_0\left(w-\frac{B_0}{A_0}\right)^2.
\end{aligned}
$$

The last term is minimized at $w=B_0/A_0$. Centering the two columns at the start would have allowed the fit to move its height at the mean input independently. The restriction $b=0$ removes that freedom.

<!-- page -->

### 6 continued · Check the restricted fit

For our device $A_0=1^2+2^2+3^2=14$ and $B_0=1(3)+2(5)+3(7)=34$. The fitted slope is $34/14=17/7$. Predictions are $17/7,34/7,51/7$. Subtract them from the three observed readings.

$$
\begin{aligned}
e_1&=3-17/7=(21-17)/7=4/7,\\
e_2&=5-34/7=(35-34)/7=1/7,\\
e_3&=7-51/7=(49-51)/7=-2/7,\\
J&=(4/7)^2+(1/7)^2+(-2/7)^2\\
&=(16+1+4)/49=21/49=3/7.
\end{aligned}
$$

The slope condition holds because $[1(4)+2(1)+3(-2)]/7=(4+2-6)/7=0$. The residual sum is $(4+1-2)/7=3/7$, which is nonzero. There is no free intercept requiring that sum to vanish.

Allowing an intercept gives the exact line $1+2x$. It produces 3, 5 and 7, so the unrestricted SSE is zero. Since $S_{xx}>0$, no other line with an intercept has that same minimum.

### 7. A negative test score

The test mean is $(900+1000+1100)/3=1000$. The squared-error sum of a reference predicting that mean is $(-100)^2+0^2+100^2=20000$.

The first model is 50 dollars high on every row. Its three residuals are all $-50$.

$$
\begin{aligned}
\mathrm{SSE}_1&=3(50^2)=7500,\\
\mathrm{MAE}_1&=(50+50+50)/3=50,\\
R_1^2&=1-7500/20000=1-0.375=0.625.
\end{aligned}
$$

For the second model each residual is $-100$.

$$
\mathrm{SSE}_2=3(100^2)=30000,\quad
\mathrm{MAE}_2=300/3=100,\quad
R_2^2=1-30000/20000=-0.5.
$$

The second model has 50 percent more squared test error than the mean reference. An OLS training fit with an intercept could always choose the training mean, so the optimal training cost cannot be higher than that baseline. The frozen test predictions were chosen without access to these labels. They have no corresponding guarantee.

<!-- page -->

### 8. Which lease has more influence?

Use a prime mark for the value after increasing just $y_k$ by $\delta$. Since the sum of labels increases by exactly $\delta$ and the row count stays fixed,

$$
\bar y'=\frac{\sum_i y_i+\delta}{n}
=\frac{\sum_i y_i}{n}+\frac{\delta}{n}
=\bar y+\frac{\delta}{n}.
$$

The inputs were unchanged. Thus $\bar x$, all the $u_i$ and $S_{xx}$ stay fixed. Use the zero sum of centered inputs to remove the label mean from the mixed sum.

$$
\begin{aligned}
S_{xy}&=\sum_i u_i(y_i-\bar y)
=\sum_i u_iy_i-\bar y\sum_i u_i\\
&=\sum_i u_i y_i-\bar y(0)=\sum_i u_i y_i.
\end{aligned}
$$

Exactly one term in this last version changes, going from $u_k y_k$ to $u_k(y_k+\delta)=u_k y_k+u_k\delta$. Hence $S_{xy}'=S_{xy}+u_k\delta$.

Write $\Delta w$ for the new fitted slope minus the old one and $\Delta b$ for the corresponding change of intercept. Here $w$ and $b$ denote the original fitted coefficients.

$$
\begin{aligned}
\Delta w&=w'-w
=\frac{S_{xy}+u_k\delta}{S_{xx}}-\frac{S_{xy}}{S_{xx}}
=\frac{u_k\delta}{S_{xx}},\\
\Delta b&=b'-b=(\bar y'-w'\bar x)-(\bar y-w\bar x)\\
&=(\bar y'-\bar y)-(w'-w)\bar x\\
&=\frac{\delta}{n}-\bar x\frac{u_k\delta}{S_{xx}}.
\end{aligned}
$$

For a new input $x_0$, subtract the predictions of the two fitted lines and use the last two formulas.

$$
\begin{aligned}
\Delta\hat y(x_0)
&=(b'+w'x_0)-(b+wx_0)\\
&=\Delta b+x_0\Delta w\\
&=\frac{\delta}{n}-\bar x\frac{u_k\delta}{S_{xx}}
+x_0\frac{u_k\delta}{S_{xx}}\\
&=\delta\left[\frac1n+\frac{(x_0-\bar x)(x_k-\bar x)}{S_{xx}}\right].
\end{aligned}
$$

Increasing any label by the same amount raises the fitted value at $x_0=\bar x$ by $\delta/n$. Away from that point the position of the changed lease matters.

<!-- page -->

### 8 continued · Revise the middle and the end separately

For the five leases, $n=5$, $\bar x=50$, $S_{xx}=1000$ and $\delta=100$. The original fitted value at area 60 is $300+12(60)=1020$.

**Increase the rent at 50.** The centered area is $50-50=0$. Substituting gives

$$
\begin{aligned}
\Delta w&=0(100)/1000=0,\\
\Delta b&=100/5-50(0)=20,\\
\Delta\hat y(60)&=20+60(0)=20.
\end{aligned}
$$

The new line is $320+12x$. Its prediction at 60 is $320+720=1040$.

**Instead increase the original rent at 70.** The centered area is $70-50=20$. This is a separate experiment starting with the original five labels.

$$
\begin{aligned}
\Delta w&=20(100)/1000=2,\\
\Delta b&=100/5-50(2)=20-100=-80,\\
\Delta\hat y(60)&=-80+60(2)=-80+120=40.
\end{aligned}
$$

The new line is $(300-80)+(12+2)x=220+14x$. Its prediction at 60 is $220+840=1060$. The revised label increased, yet the intercept fell because the line tilted upward around its new mean height.

**Verify by refitting.** Python position 2 refers to area 50 and position 4 to area 70. Copy the original labels inside the loop so the second change never inherits the first.

```python
# Run after Section 7.1.
for k, expected in [(2, [320, 12, 1040]), (4, [220, 14, 1060])]:
    revised = y.copy()
    revised[k] += 100
    intercept, slope = fit_line_np(x, revised)
    at_sixty = intercept + slope * 60
    np.testing.assert_allclose([intercept, slope, at_sixty], expected)
    print(intercept, slope, at_sixty)
```

Expected output

```text
320.0 12.0 1040.0
220.0 14.0 1060.0
```

<!-- page -->

### 9. Two features that move together

The input means are $(1+2+3+4)/4=2.5$ and $(0+0+1+1)/4=0.5$. The label mean is $(5+7+12+14)/4=38/4=9.5$. Subtract each column’s own mean to obtain the centered quantities.

| Row | $u=x-2.5$ | $v=p-0.5$ | $r=y-9.5$ |
|--:|--:|--:|--:|
| 1 | −1.5 | −0.5 | −4.5 |
| 2 | −0.5 | −0.5 | −2.5 |
| 3 | 0.5 | 0.5 | 2.5 |
| 4 | 1.5 | 0.5 | 4.5 |

The five dot products used by the elimination formula are

$$
\begin{aligned}
U&=2.25+0.25+0.25+2.25=5,\\
V&=0.25+0.25+0.25+0.25=1,\\
C&=0.75+0.25+0.25+0.75=2,\\
P&=6.75+1.25+1.25+6.75=16,\\
Q&=2.25+1.25+1.25+2.25=7.
\end{aligned}
$$

The two centered columns have dot product 2, so they are not orthogonal. The determinant is $D=UV-C^2=5(1)-2^2=5-4=1$. The nonzero value allows a unique solution.

$$
\begin{aligned}
w&=(VP-CQ)/D=[1(16)-2(7)]/1=16-14=2,\\
c&=(UQ-CP)/D=[5(7)-2(16)]/1=35-32=3,\\
b&=9.5-2(2.5)-3(0.5)=9.5-5-1.5=3.
\end{aligned}
$$

The four predictions from $3+2x+3p$ are $3+2=5$, $3+4=7$, $3+6+3=12$ and $3+8+3=14$. Every residual vanishes.

Ignoring $p$ changes the fitted slope to $P/U=16/5=3.2$. The associated intercept is $9.5-3.2(2.5)=9.5-8=1.5$. Larger $x$ values tend to occur with $p=1$ in this sample. The one-feature slope absorbs some of the associated increase. A nonzero dot product need not prevent us from estimating both weights.

<!-- page -->

### 10. How large a step is safe?

We change the slope while adjusting the intercept to keep the line through the means. Let $s=w-12$ be the signed distance of the proposed slope from the optimum. For a nonzero change $h$, the new distance is $s+h$.

$$
\begin{aligned}
F(w+h)-F(w)
&=[5600+1000(s+h)^2]-[5600+1000s^2]\\
&=1000(s^2+2sh+h^2-s^2)\\
&=2000sh+1000h^2,\\
\frac{F(w+h)-F(w)}{h}&=2000s+1000h.
\end{aligned}
$$

As $h$ approaches zero, $F'(w)=2000s=2000(w-12)$. Substitute this into the update and subtract the optimal slope from both sides.

$$
\begin{aligned}
w_{\rm new}-12&=w-\eta\,2000(w-12)-12\\
&=(w-12)-2000\eta(w-12)\\
&=(1-2000\eta)(w-12).
\end{aligned}
$$

The cost above the minimum is $1000(w-12)^2$. When $w\ne12$, this quantity is positive. Divide the new excess cost by the original excess cost.

$$
\frac{F(w_{\rm new})-5600}{F(w)-5600}
=\frac{1000(1-2000\eta)^2(w-12)^2}{1000(w-12)^2}
=(1-2000\eta)^2.
$$

To strictly reduce the cost we need this square to be below 1. A real number has square below 1 exactly when it lies between $-1$ and 1. Subtract 1 throughout, then divide by a negative number, reversing both inequalities.

$$
\begin{aligned}
-1&<1-2000\eta<1\\
-2&<-2000\eta<0\\
2/2000&>\eta>0.
\end{aligned}
$$

Thus $0<\eta<0.001$. The choice $\eta=1/2000=0.0005$ makes the multiplier zero and reaches the optimum in one step. At $\eta=0.001$ the multiplier is $-1$. We jump across the minimum without improving the cost.

At fixed intercept, changing the slope by $h$ changes prediction $i$ by $hx_i$. With the line pinned at the means, the change is $h(x_i-\bar x)$. Their squared sums differ, so the safe range derived here belongs to this particular update. Chapter 5 turns that observation into a training loop.
