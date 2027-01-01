# Chapter 7 · Sigmoid and Binary Cross-Entropy

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 2 · Losses**

## 1. Why it matters in AI

An email arrives from a sender missing from your address book. The subject line says “Your appointment is confirmed.” Your first filter gives it a 51 percent chance of being spam. Your second says 99 percent. Both would send it to the spam folder if the rule were “block anything over 50 percent.”

Then you learn that the message really was from your dentist.

Both filters made the same decision. Should they receive the same penalty? If we count only correct decisions, they do. But the second filter gave the true outcome just one chance in a hundred. A learning rule can use that difference.

**Spam** means unwanted bulk email in this chapter. A **label** records the outcome we want to predict. We use 1 for spam and 0 for legitimate mail. **Binary classification** is the task of distinguishing two possible classes. We will learn a number between zero and one that estimates the probability of class 1.

Two ideas do most of the work. The **sigmoid** turns a score that can be any real number into a probability. **Binary cross-entropy** (BCE) is a loss that charges a larger penalty when a model assigns less probability to the outcome that actually occurs. A loss is the numerical cost used to guide learning.

### A real example from email filtering

The [Spambase dataset at the UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/94/spambase) contains 4,601 email records. Each record has 57 numerical inputs, including frequencies of selected words and characters and measurements of runs of capital letters. Its final class label identifies spam or legitimate mail.

A **feature** is information available when we make a prediction. Even a useful feature can occur in both classes. An email containing the word “free” might advertise a prize or confirm a free appointment. The training procedure needs a way to learn from contradictory examples.

We will use small, invented tables so every calculation can be checked by hand. Our two features will record whether the subject contains the word “offer” and whether the sender is unfamiliar. No actual email or contact list is needed.

> **Our puzzle.** The fitted filter will give the appointment message a spam probability of 0.75. We will derive that number, work out how much the filter should learn from a correction and show why delivering this particular message can still be the sensible action.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Probabilities and odds

A **probability** is a number from 0 to 1 describing how likely an event is. Multiply it by 100 to express it as a percentage. Write $Y$ for the unknown label before we check a message and $y$ for its observed value afterward. A variable with outcomes 0 and 1 is called a **Bernoulli variable**.

Let $p$ be the probability the model assigns to $Y=1$. The two outcomes are mutually exclusive and cover every possibility, so their probabilities add to one. The probability of $Y=0$ is therefore $1-p$. If $p=0.75$, the model assigns 0.25 to legitimate mail.

A **conditional probability** uses specified information. In the expression $\Pr(Y=1\mid X=x)$, $\Pr$ means probability, $X$ denotes an input and the vertical bar means “given.” It asks about spam among messages with input value $x$. That fraction may differ from the fraction across the whole mailbox.

For $0<p<1$, the **odds** in favor of spam compare its probability with that of legitimate mail.

$$
o=\frac{p}{1-p}.
$$

For $p=3/4$, the odds are $(3/4)/(1/4)=3$. We can say “three to one.” If 30 of 40 messages are spam, the observed fraction is $30/40$ and the observed odds are $30/10$. These use different denominators.

To recover a probability from positive odds, multiply by $1-p$, expand and collect the terms containing $p$.

$$
\begin{aligned}
o(1-p)&=p,\\
o-op&=p,\\
o&=p+op=p(1+o),\\
p&=\frac{o}{1+o}.
\end{aligned}
$$

| Probability of spam | Probability of legitimate mail | Odds of spam |
|--:|--:|--:|
| $1/10$ | $9/10$ | $1/9$ |
| $1/4$ | $3/4$ | $1/3$ |
| $1/2$ | $1/2$ | $1$ |
| $3/4$ | $1/4$ | $3$ |
| $9/10$ | $1/10$ | $9$ |

Odds can exceed one. They cannot be negative. Our next operation will turn them into a score that can have either sign.

<!-- page -->

### 2.2 Exponentials and natural logarithms

The **exponential function** $\exp(t)=e^t$ raises the constant $e\approx2.71828$ to the power $t$. Here $e$ is the base of the natural logarithm. We will write prediction errors explicitly to avoid confusing it with the residual notation from Chapter 6.

For real numbers $s$ and $t$, the exponential obeys

$$
e^0=1,\qquad e^{s+t}=e^s e^t,\qquad
e^{-t}=\frac{1}{e^t}.
$$

The result is strictly positive for every finite input. The **natural logarithm** $\ln r$ of a positive number $r$ answers the question “What power of $e$ gives $r$?” These functions undo each other.

$$
e^{\ln r}=r,\qquad \ln(e^t)=t.
$$

For positive $r$ and $s$, multiplying numbers adds their logarithms. To see why, put $a=\ln r$ and $b=\ln s$. Then $r=e^a$, $s=e^b$ and

$$
\ln(rs)=\ln(e^a e^b)=\ln(e^{a+b})=a+b=\ln r+\ln s.
$$

Likewise $r/s=e^{a-b}$, so $\ln(r/s)=\ln r-\ln s$. Since $\ln 1=0$, we have $\ln(1/r)=-\ln r$. For example, $\ln 3\approx1.0986$ and $\ln(1/3)\approx-1.0986$. A positive number below one has a negative logarithm.

### 2.3 Summing a cost over observations

For $n$ messages, the index $i$ names one message. Write $\ell_i$ for its loss. The symbol $\sum$ means add the listed quantities. The average loss is

$$
L=\frac1n\sum_{i=1}^{n}\ell_i
=\frac{\ell_1+\cdots+\ell_n}{n}.
$$

An **expectation** is an average weighted by probabilities. Suppose spam occurs with probability $q$ and legitimate mail with probability $1-q$. If their respective costs are $c_1$ and $c_0$, the expected cost is $q c_1+(1-q)c_0$. For example, if one in four messages is spam and we pay two units only for spam, the expected cost is $(1/4)(2)+(3/4)(0)=0.5$ units per message.

Throughout this chapter $q$ will describe an underlying chance or a specified fraction in a table. The model’s proposed probability $p$ can differ from it.

<!-- page -->

### 2.4 The calculus we will use

A **derivative** measures the local rate at which a function changes. For a function $f$ at input $t$, take the ratio $[f(t+h)-f(t)]/h$ with $h\ne0$ and ask what value it approaches as $h$ tends to zero. We write the result $f'(t)$ or $df/dt$.

The **chain rule** describes a sequence of changes. If $t$ changes $u$ and $u$ changes $v$, the local rate from $t$ to $v$ multiplies the two rates.

$$
\frac{dv}{dt}=\frac{dv}{du}\frac{du}{dt}.
$$

For example, if $u=3t+1$ and $v=u^2$, then $du/dt=3$ and $dv/du=2u$. Thus $dv/dt=2u(3)=6(3t+1)$. We will use this rule when a weight changes a score, the score changes a probability and the probability changes a loss.

We use the basic calculus fact that $e$ is the base for which the exponential’s slope at zero equals 1. The slope anywhere else follows from the difference quotient.

$$
\frac{e^{t+h}-e^t}{h}=e^t\frac{e^h-1}{h}.
$$

The last fraction approaches 1 as $h$ approaches zero. Hence $d(e^t)/dt=e^t$. For $r>0$ put $u=\ln r$, so $e^u=r$. Differentiate both sides with respect to $r$.

$$
e^u\frac{du}{dr}=1,\qquad
r\frac{du}{dr}=1,\qquad
\frac{d}{dr}\ln r=\frac1r.
$$

If $u$ itself varies with $t$, the derivative of $1/u$ is $-u'/u^2$ wherever $u\ne0$. This follows by differentiating $u^{-1}$ using the power rule, $d(u^k)/du=ku^{k-1}$, and applying the chain rule.

### 2.5 Updating several numbers together

A **parameter** is an adjustable number in a model. A **partial derivative** varies one parameter while holding the others fixed. The **gradient** is the list of these partial derivatives in a specified order. **Gradient descent** subtracts a small positive multiple of the gradient from the current parameters. We call that multiplier the **learning rate**, written $\eta$. Chapter 5 computed all components at the same old settings before making an update. We will do the same here.

<!-- page -->

## 3. Intuition · A dial marked in odds

Imagine a dial set at even odds. The chances of spam and legitimate mail are equal. Each clockwise click multiplies the odds of spam by three. Each counterclockwise click divides them by three.

| Clicks from the center | Spam odds | Spam probability |
|--:|--:|--:|
| $-2$ | $1/9$ | 0.10 |
| $-1$ | $1/3$ | 0.25 |
| 0 | 1 | 0.50 |
| 1 | 3 | 0.75 |
| 2 | 9 | 0.90 |

Moving from even odds to three-to-one adds 25 percentage points. Moving from three-to-one to nine-to-one adds just 15. The same turn changes the probability by a different amount depending on where the dial starts.

A **logit** is the natural logarithm of the odds. Call this score $z$. Each clockwise click adds $\ln 3$ to $z$ because multiplying odds adds their logarithms. Each counterclockwise click subtracts it. The sigmoid, written $\sigma$ (Greek sigma), translates this score back into a probability. It lets the dial move continuously between clicks.

![An S-shaped sigmoid curve maps a score of minus ln 3 to probability 0.25, zero to 0.5, and ln 3 to 0.75.](figures/ch07-sigmoid.svg)

*Figure 7.1. The horizontal position is a logit. The vertical position is the probability of class 1. A fixed horizontal move changes probability most rapidly near the center.*

A model can start with a negative score and add a contribution for each feature. A sender outside the address book might turn the dial clockwise. A different feature might turn it back. The contributions need not be whole clicks, and training will determine how large they are.

> **Try it.** At two clicks below center, the odds are $1/9$. A feature adds three clicks. The odds become $(1/9)(3^3)=3$, which gives a probability of $3/(1+3)=0.75$.

<!-- page -->

### The price of confidence

Picture a forecaster dividing one unit of belief between two sealed envelopes, one marked “spam” and one marked “legitimate.” Once a reviewer supplies the label, open the matching envelope. The larger the share placed there, the smaller the penalty.

For a share $r$ on the observed outcome, the penalty is $-\ln r$. A share of one costs zero. A share of one half costs $-\ln(1/2)=\ln2\approx0.6931$. Cutting the share in half again adds another $\ln2$ because $-\ln(r/2)=-\ln r+\ln2$.

The **nat** is the unit of this logarithmic penalty when we use natural logarithms. The horizontal axis below always shows the probability of **spam**, even when the observed message is legitimate.

![Two cross-entropy curves versus predicted spam probability. At 0.75 the loss is 0.288 for spam and 1.386 for legitimate mail.](figures/ch07-bce.svg)

*Figure 7.2. For spam, read the decreasing curve. For legitimate mail, read the increasing curve. The penalty keeps rising beyond the drawing as the probability assigned to the true class approaches zero.*

At a spam probability of 0.75 the matching envelope holds either 0.75 or 0.25. If the email is spam, the loss is $-\ln(0.75)\approx0.288$. If it is legitimate, the loss is $-\ln(0.25)\approx1.386$.

### Return to the dentist’s email

The dentist’s message was legitimate. A forecast of 0.51 for spam left 0.49 for the true class and costs $-\ln(0.49)\approx0.7133$. A forecast of 0.99 left only 0.01 and costs $-\ln(0.01)\approx4.6052$. The difference is $\ln(0.49/0.01)=\ln49\approx3.8918$ nats. One filter put 49 times as much probability on what actually happened. Counting wrong decisions alone misses that information.

<!-- page -->

## 4. Formal definitions

### 4.1 Logistic regression

A **binary feature** takes values 0 and 1. Our filter has two such features, measured when the message arrives.

| Symbol | Value 1 | Value 0 |
|:--|:--|:--|
| $x$ | Subject includes the word “offer” | Word absent |
| $u$ | Sender absent from address book | Sender in address book |
| $y$ | Reviewer labels message spam | Reviewer labels message legitimate |

The first two rows are inputs. The final row is the target to be predicted. Let $b$ be the **intercept**, the score when both features are zero. Let $w$ and $v$ be **weights**, the amounts added to that score when $x$ or $u$ turns on with the other held fixed.

$$
z=b+wx+vu,\qquad
p=\sigma(z)=\frac{1}{1+e^{-z}}.
$$

The score $z$ can be any finite real number. The predicted spam probability $p$ is strictly between zero and one in exact arithmetic. The probability assigned to legitimate mail is $1-p$. The model is called **logistic regression** because the log of the odds is a linear combination of features and an intercept. Its output here is used for classification.

A **threshold** $\tau$ (Greek tau) is a probability cutoff for acting on the prediction. We will quarantine a message, meaning place it in a separate folder for review, when $p\geq\tau$. Our predicted class $\hat y$ is then

$$
\hat y=
\begin{cases}
1 & p\geq\tau,\\
0 & p<\tau.
\end{cases}
$$

The hat indicates a predicted label. It helps to keep three quantities separate.

| Quantity | Example | Meaning |
|:--|:--|:--|
| $z$ | $\ln3\approx1.0986$ | Log of the estimated odds |
| $p$ | 0.75 | Estimated probability of spam |
| $\hat y$ | 0 at $\tau=0.8$ | Action selected by a rule |

Changing the threshold changes the action for some messages. It leaves the fitted probabilities and the loss on those probabilities untouched. In particular, we will train with the score and the observed label before choosing an action rule.

<!-- page -->

### 4.2 Binary cross-entropy

For one binary label $y$ and probability $0<p<1$, the loss is

$$
\ell(p,y)=-\big[y\ln p+(1-y)\ln(1-p)\big].
$$

The terms $y$ and $1-y$ act as switches. The first selects the log probability of spam when $y=1$. The second selects the log probability of legitimate mail when $y=0$. For $n$ examples with scores $z_i$, predicted probabilities $p_i=\sigma(z_i)$ and labels $y_i$, the **training objective** is the average loss we minimize.

$$
L(b,w,v)=\frac1n\sum_{i=1}^{n}\ell(p_i,y_i).
$$

The **cross-entropy** between a distribution of outcomes and a model is the expected negative log probability the model assigns to those outcomes. A **distribution** specifies each outcome and its probability. If the true spam probability is $q$ and our model proposes $p$, the binary cross-entropy is

$$
H(q,p)=-q\ln p-(1-q)\ln(1-p).
$$

A training label is a special case with all the weight on one observed outcome. Across repeated examples we use their average loss. The **entropy** $H(q,q)$ is the expected log loss when the proposed probabilities match the true ones. We will prove why this is the smallest possible expected score.

### 4.3 Reading a classifier’s report

A **positive** label is class 1, which means spam in our convention. A **negative** label is class 0. The table below is called a **confusion matrix**. It groups decisions by what actually happened.

| Observed class | Deliver, $\hat y=0$ | Quarantine, $\hat y=1$ |
|:--|:--|:--|
| Legitimate, $y=0$ | True negative (TN) | False positive (FP) |
| Spam, $y=1$ | False negative (FN) | True positive (TP) |

**Accuracy** is the fraction of correct decisions, $(\mathrm{TN}+\mathrm{TP})/n$. If we charge four units for a false positive and one for a false negative, the total decision cost is $4\mathrm{FP}+\mathrm{FN}$. Correct decisions cost zero in this example.

A model is **calibrated** if, among messages assigned probability $p$, the actual fraction of spam matches $p$ in the population. A calibrated score of 0.75 still allows legitimate messages. One such message cannot settle whether the model is calibrated. The action rule we derive later will assume the probabilities represent the risks faced by the user.

<!-- page -->

## 5. Deriving the probability, the loss and the update

### 5.1 Why the sigmoid gives log-odds a probability scale

Suppose we want each feature to add a fixed amount to the logarithm of the odds. This is a modeling choice. It tells us precisely which function we need to turn the sum into a probability.

Start with the definition of the score and exponentiate both sides. Then solve for $p$.

$$
\begin{aligned}
z&=\ln\left(\frac{p}{1-p}\right),\\
e^z&=\frac{p}{1-p},\\
e^z(1-p)&=p,\\
e^z-pe^z&=p,\\
e^z&=p+pe^z=p(1+e^z),\\
p&=\frac{e^z}{1+e^z}.
\end{aligned}
$$

Because $e^z$ is positive, we can divide numerator and denominator by it.

$$
p=\frac{e^z/e^z}{1/e^z+e^z/e^z}
=\frac{1}{e^{-z}+1}=\sigma(z).
$$

The numerator is positive and the denominator is greater than one. Therefore $0<\sigma(z)<1$ for any finite $z$. At zero we get $1/(1+1)=1/2$. As $z$ grows large and positive, $e^{-z}$ approaches zero and $p$ approaches one. For increasingly negative $z$, $e^{-z}$ grows and $p$ approaches zero.

### Read a coefficient in odds

Let the old score be $z$ and suppose one feature adds a weight $w$. The ratio of new to old odds is

$$
\frac{e^{z+w}}{e^z}=\frac{e^z e^w}{e^z}=e^w.
$$

When $w=\ln3$, the odds multiply by three. At a starting probability of 0.10 this gives odds $(1/9)(3)=1/3$ and probability $1/4$. At a starting probability of 0.50 it gives odds $1(3)=3$ and probability $3/4$. The change in probability depends on the starting score. The multiplication of odds does not.

This association describes the fitted model. It cannot establish that inserting a word into a legitimate message causes the message to become spam.

<!-- page -->

### 5.2 Find the slope of the sigmoid

The **complement** of an event is the event that it does not happen. We can obtain the probability of the complement by reversing the sign of the score.

$$
\begin{aligned}
1-\sigma(z)
&=1-\frac{e^z}{1+e^z}\\
&=\frac{1+e^z-e^z}{1+e^z}\\
&=\frac{1}{1+e^z}=\sigma(-z).
\end{aligned}
$$

Now put $r=1+e^{-z}$, so $p=1/r$. The inner exponent $-z$ has derivative $-1$. The derivative of its exponential is $e^{-z}(-1)=-e^{-z}$. Apply the reciprocal rule and then substitute back.

$$
\begin{aligned}
\frac{dr}{dz}&=-e^{-z},\\
\frac{dp}{dz}
&=\frac{dp}{dr}\frac{dr}{dz}\\
&=\left(-\frac1{r^2}\right)(-e^{-z})\\
&=\frac{e^{-z}}{(1+e^{-z})^2}\\
&=\frac1{1+e^{-z}}\frac{e^{-z}}{1+e^{-z}}\\
&=p\left(1-\frac1{1+e^{-z}}\right)=p(1-p).
\end{aligned}
$$

The derivative is positive, so larger scores always give larger probabilities. To find where the slope is greatest, complete a square.

$$
\begin{aligned}
p(1-p)&=p-p^2\\
&=\tfrac14-(p^2-p+\tfrac14)\\
&=\tfrac14-(p-\tfrac12)^2.
\end{aligned}
$$

The square is smallest at $p=1/2$. The largest possible derivative is therefore $1/4$, reached at $z=0$. At $p=0.99$ the derivative is just $0.99(0.01)=0.0099$.

**Saturation** means that a large change in score produces very little change in the probability near an endpoint. It might appear that a confidently wrong prediction must learn extremely slowly. To answer that question we must also differentiate the loss.

<!-- page -->

### 5.3 Derive the cost of a labeled message

For a binary label $y$, write $r(y)$ for the probability the model assigned to the outcome we observed. The two possible values can be combined using exponents.

$$
r(y)=p^y(1-p)^{1-y}.
$$

Check both cases. When $y=1$ the expression is $p^1(1-p)^0=p$. When $y=0$ it is $p^0(1-p)^1=1-p$. The bases are positive for every finite logit.

Why take a logarithm? Suppose two outcomes are **conditionally independent** under our model, meaning their joint probability given the inputs is the product of their separate probabilities. If those probabilities are $r_1$ and $r_2$, the joint probability is $r_1r_2$. We would like the total cost of recording both outcomes to add.

$$
-\ln(r_1r_2)=-\ln r_1-\ln r_2.
$$

The logarithm converts a product into a sum. It increases with its argument, so negating it makes a more probable observation less costly. The largest possible probability is one and $-\ln1=0$. As the probability assigned to what actually happened approaches zero, the cost grows without bound.

Apply this rule to a single observation. For exponents 0 and 1 we can check the identity $\ln(r^k)=k\ln r$ directly. At zero both sides equal zero, and at one both equal $\ln r$.

$$
\begin{aligned}
\ell(p,y)&=-\ln r(y)\\
&=-\ln\left[p^y(1-p)^{1-y}\right]\\
&=-\left[\ln(p^y)+\ln((1-p)^{1-y})\right]\\
&=-y\ln p-(1-y)\ln(1-p).
\end{aligned}
$$

For $n$ conditionally independent observed labels, write $\prod_i r_i$ for the product of the assigned probabilities. Repeating the two-factor calculation gives

$$
-\ln\left(\prod_{i=1}^n r_i\right)=\sum_{i=1}^n(-\ln r_i).
$$

Dividing by $n$ gives mean BCE. Taking the logarithm preserves which model gives the largest joint probability, and the minus sign makes it a minimization problem. Chapter 9 will develop that argument further.

The individual scoring rule also makes sense without independence. The assumption here is used to interpret the sum as the negative logarithm of a product model for the entire table.

<!-- page -->

### 5.4 Differentiate BCE with respect to probability

Hold the observed label $y$ fixed. For the first term of $\ell$, the derivative of $\ln p$ is $1/p$. For the second, apply the chain rule to $\ln(1-p)$. The inside has derivative $-1$.

$$
\begin{aligned}
\frac{d}{dp}[-y\ln p]&=-\frac{y}{p},\\
\frac{d}{dp}[-(1-y)\ln(1-p)]
&=-(1-y)\frac{1}{1-p}(-1)\\
&=\frac{1-y}{1-p}.
\end{aligned}
$$

Add the two terms over the common denominator $p(1-p)$.

$$
\begin{aligned}
\frac{\partial\ell}{\partial p}
&=-\frac{y}{p}+\frac{1-y}{1-p}\\
&=\frac{-y(1-p)}{p(1-p)}+\frac{p(1-y)}{p(1-p)}\\
&=\frac{-y+yp+p-py}{p(1-p)}\\
&=\frac{p-y}{p(1-p)}.
\end{aligned}
$$

For $y=1$ the result reduces to $-1/p$. For $y=0$ it becomes $1/(1-p)$. Getting close to zero probability for the true class makes the magnitude very large.

### 5.5 Continue through the sigmoid

The score $z$ changes $p$ and $p$ changes the loss. Multiply the two rates we just calculated.

$$
\begin{aligned}
\frac{\partial\ell}{\partial z}
&=\frac{\partial\ell}{\partial p}\frac{dp}{dz}\\
&=\frac{p-y}{p(1-p)}p(1-p)\\
&=p-y.
\end{aligned}
$$

We canceled a product that is nonzero for finite logits in exact arithmetic. With $p=0.01$ and $y=1$, the probability derivative is $-100$ and the sigmoid derivative is $0.0099$. The product is $-0.99$. A small sigmoid derivative can coexist with a strong correction to the score.

> **Keep the sign straight.** The derivative is predicted probability minus observed label. A descent update subtracts that derivative. When spam was underestimated, $p-1<0$, so the update raises an independently adjustable score.

<!-- page -->

### 5.6 Pass the error back to the parameters

For one message define $d=p-y$. Its logit is $z=b+wx+vu$. Increasing $b$ by $h$ adds $h$ to the logit. Increasing $w$ by $h$ adds $hx$. Increasing $v$ by $h$ adds $hu$. Divide each change by $h$ to obtain the three partial derivatives of $z$.

$$
\frac{\partial z}{\partial b}=1,\qquad
\frac{\partial z}{\partial w}=x,\qquad
\frac{\partial z}{\partial v}=u.
$$

Apply the chain rule once for each parameter.

$$
\begin{aligned}
\frac{\partial\ell}{\partial b}
&=\frac{\partial\ell}{\partial z}\frac{\partial z}{\partial b}=d,\\
\frac{\partial\ell}{\partial w}
&=\frac{\partial\ell}{\partial z}\frac{\partial z}{\partial w}=dx,\\
\frac{\partial\ell}{\partial v}
&=\frac{\partial\ell}{\partial z}\frac{\partial z}{\partial v}=du.
\end{aligned}
$$

A **batch** is the group of observations used to calculate one update. For $n$ rows in the batch, average each component. Let $d_i=p_i-y_i$.

$$
g_b=\frac1n\sum_i d_i,\qquad
g_w=\frac1n\sum_i x_i d_i,\qquad
g_v=\frac1n\sum_i u_i d_i.
$$

The next update is $(b,w,v)-\eta(g_b,g_w,g_v)$. All three derivatives use the same old parameters. A row with $x_i=0$ has no direct contribution to the gradient of $w$. It can still affect the intercept and the other weight.

### The linear algebra version

A **matrix** is a rectangular array of numbers. Let $A$ have $n$ rows with row $i$ equal to $[1,x_i,u_i]$. A **vector** is an ordered list, written here as a column. Use $\boldsymbol\theta=(b,w,v)^{\mathsf T}$ for the parameters and $\mathbf d$ for the column of errors. The superscript $\mathsf T$ means **transpose**, exchanging rows and columns.

Multiplying $A$ by $\boldsymbol\theta$ takes each row’s dot product with the parameter vector. A dot product multiplies matching entries and adds. This yields all logits. Transposing $A$ makes its columns into rows. Their dot products with $\mathbf d$ give the three sums above. Thus $\mathbf z=A\boldsymbol\theta$ and the gradient is $A^{\mathsf T}\mathbf d/n$.

<!-- page -->

### 5.7 Why the true probability minimizes expected BCE

Imagine many messages with the same information visible to the model. Let the true chance of spam in this group be $q$. The filter must issue one probability $p$ to all of them. Its expected loss is

$$
H(q,p)=q(-\ln p)+(1-q)(-\ln(1-p)).
$$

For $0<q<1$, hold $q$ fixed and differentiate with respect to $p$. Section 5.4 used only that the weight in front of each log is constant, so we can replace $y$ by $q$.

$$
\begin{aligned}
\frac{\partial H}{\partial p}
&=-\frac{q}{p}+\frac{1-q}{1-p}\\
&=\frac{-q(1-p)+p(1-q)}{p(1-p)}\\
&=\frac{-q+qp+p-pq}{p(1-p)}
=\frac{p-q}{p(1-p)}.
\end{aligned}
$$

The denominator is positive throughout the allowed range. If $p<q$, the derivative is negative and increasing $p$ reduces the loss. If $p>q$, the derivative is positive and decreasing $p$ helps. At $p=q$ the derivative is zero. This proves that the unique best forecast is $p=q$.

A loss with this property is called a **strictly proper scoring rule**. In expectation it rewards reporting the true probability. This is a claim about the objective. A small sample, missing features or an overly restrictive prediction rule can still produce poor probabilities.

### Boundary cases

If $q=0$, the expected loss reduces to $-\ln(1-p)$ and grows with $p$. Its lowest possible value is zero at $p=0$ if exact endpoints are allowed. If $q=1$, the loss is $-\ln p$ and the preferred probability is one. A finite sigmoid score can approach either endpoint without attaining it.

When a class has zero probability we omit its zero-weight term, or equivalently use the limiting convention $0\ln0=0$ in entropy expressions. A model assigning zero probability to an outcome that actually occurs suffers infinite log loss. Ordinary computer arithmetic will not infer these conventions for us.

> **One email is not a group.** A legitimate message assigned 0.75 for spam produces a large correction. If three out of every four comparable messages really are spam, continually issuing 0.75 is optimal in expectation. The occasional correction is part of learning that frequency.

<!-- page -->

### 5.8 What a group of repeated inputs teaches

Suppose $m$ messages have identical features and $s$ are spam. They receive a common score $z$ and probability $p$. Let $q=s/m$ be the observed spam fraction. Their average BCE is

$$
\begin{aligned}
L_{\rm group}
&=\frac{-s\ln p-(m-s)\ln(1-p)}{m}\\
&=-\frac{s}{m}\ln p-\left(1-\frac{s}{m}\right)\ln(1-p)\\
&=H(q,p).
\end{aligned}
$$

If $0<s<m$, Section 5.7 gives $p_*=s/m$, where a star denotes the minimizing value. Convert it to a logit.

$$
\begin{aligned}
z_*&=\ln\left(\frac{s/m}{1-s/m}\right)\\
&=\ln\left(\frac{s/m}{(m-s)/m}\right)\\
&=\ln\left(\frac{s}{m-s}\right).
\end{aligned}
$$

We can also see the balance in the score derivative. Sum the $s$ terms $p-1$ and the $m-s$ terms $p-0$.

$$
\begin{aligned}
\frac{dL_{\rm group}}{dz}
&=\frac{s(p-1)+(m-s)p}{m}\\
&=\frac{sp-s+mp-sp}{m}=p-\frac{s}{m}.
\end{aligned}
$$

The derivative of this expression is the **second derivative** of the loss with respect to the score. It measures how fast the first derivative changes. Since $s/m$ is constant, it equals $dp/dz=p(1-p)>0$. Our derivative increases throughout the finite score range and crosses zero exactly once for a mixed group.

### Combining different groups

Use $j$ to index groups. Group $j$ contains $m_j$ rows with mean loss $L_j$. Its total loss is $m_jL_j$, so the mean over the entire table is

$$
L=\frac{\sum_j m_j L_j}{\sum_j m_j}.
$$

Giving every group the same weight regardless of size would give each member of a small group more influence than each member of a large group. Our unit of evaluation is one email.

**A constraint to check.** A single model may be unable to match every group fraction. Write $z_{xu}$ for the score at the indicated feature pair. Our model requires $z_{00}+z_{11}=b+(b+w+v)=(b+w)+(b+v)=z_{10}+z_{01}$. We will check this condition in Example 4.

<!-- page -->

### 5.9 When a best finite score does not exist

A model can separate a training table **perfectly** when it can produce a strictly positive score for every spam example and a strictly negative score for every legitimate one. This is called **complete separation**. At threshold 0.5 it already makes every decision correctly. Can the BCE still improve?

Consider only one feature $x$, with label 0 at $x=0$ and label 1 at $x=1$. For any positive number $t$, take $b=-t$ and $w=2t$. The two scores are

$$
z_0=-t+2t(0)=-t,\qquad
z_1=-t+2t(1)=t.
$$

The probability assigned to the true outcome is $1-\sigma(-t)=\sigma(t)$ on the first row and $\sigma(t)$ on the second. Their average loss is

$$
\begin{aligned}
L(t)&=\frac{-\ln\sigma(t)-\ln\sigma(t)}{2}\\
&=-\ln\left(\frac1{1+e^{-t}}\right)\\
&=-[\ln1-\ln(1+e^{-t})]=\ln(1+e^{-t}).
\end{aligned}
$$

| $t$ | True-class probability on both rows | Accuracy | Mean BCE |
|--:|--:|--:|--:|
| 1 | 0.731059 | 100% | 0.313262 |
| 3 | 0.952574 | 100% | 0.048587 |
| 6 | 0.997527 | 100% | 0.002476 |
| 12 | 0.999994 | 100% | 0.000006 |

For finite $t$, $e^{-t}>0$, so the logarithm is strictly positive. As $t$ grows, $e^{-t}$ approaches zero and the loss approaches $\ln1=0$. No finite $t$ achieves that value. For our linear score, multiplying every parameter by a common factor also multiplies the entire score by that factor. With strict separation, a factor greater than one therefore increases every true-class probability.

In a training log this can look like perfect accuracy, a falling loss and continually growing weights. Check the data for separation and watch performance on separate validation examples. Later chapters cover limiting parameter growth and stopping training. Our main table deliberately includes both labels in every feature group so that its preferred scores are finite.

<!-- page -->

### 5.10 Calculate BCE from a score without losing the answer

The sigmoid never reaches zero or one in exact arithmetic. A computer has only finitely many representable numbers. A large exponential can exceed the largest number it can store, called **overflow**. A tiny positive number can round to zero, an extreme form of **underflow**. Adding a very small positive number to 1 can also round back to 1.

For $z=1000$ a computed sigmoid may be exactly one. If the observed label is zero, calculating $-\ln(1-p)$ then asks for the log of zero. The true loss is large but finite. We can avoid the fragile subtraction by working directly with $z$.

Write $B(z,y)=\ell(\sigma(z),y)$ for BCE as a function of the logit. We have $p=e^z/(1+e^z)$ and $1-p=1/(1+e^z)$. Apply the quotient rule for logarithms.

$$
\begin{aligned}
\ln p&=\ln(e^z)-\ln(1+e^z)=z-\ln(1+e^z),\\
\ln(1-p)&=\ln1-\ln(1+e^z)=-\ln(1+e^z).
\end{aligned}
$$

Substitute into BCE and collect the common terms.

$$
\begin{aligned}
B(z,y)
&=-y[z-\ln(1+e^z)]-(1-y)[-\ln(1+e^z)]\\
&=-yz+y\ln(1+e^z)+(1-y)\ln(1+e^z)\\
&=-yz+[y+1-y]\ln(1+e^z)\\
&=\ln(1+e^z)-yz.
\end{aligned}
$$

The function $\operatorname{softplus}(z)=\ln(1+e^z)$ is called **softplus**. Its derivative gives an independent check. Differentiate the log, then its argument.

$$
\frac{\partial B}{\partial z}
=\frac{1}{1+e^z}e^z-y
=\frac{e^z}{1+e^z}-y=p-y.
$$

The algebra is correct, yet computing $e^{1000}$ directly still overflows in ordinary 64-bit arithmetic. If $y=1$ we also risk subtracting two nearly equal large numbers. The next step removes both problems.

<!-- page -->

### 5.11 Rearrange the exponential before evaluating it

Let $a$ be any real number. We seek a stable way to compute $\ln(1+e^a)$. When $a>0$, factor out the larger term $e^a$.

$$
\begin{aligned}
1+e^a&=e^a(e^{-a}+1),\\
\ln(1+e^a)&=\ln(e^a)+\ln(1+e^{-a})\\
&=a+\ln(1+e^{-a}).
\end{aligned}
$$

When $a\leq0$, the original exponential is already at most one. The two cases combine using $\max(0,a)$, the larger of zero and $a$, and $|a|$, the distance from zero.

$$
\operatorname{softplus}(a)=\max(0,a)+\ln(1+e^{-|a|}).
$$

For positive $a$, the maximum is $a$ and $-|a|=-a$. For nonpositive $a$, the maximum is 0 and $-|a|=a$. Thus every exponential we actually compute has a nonpositive argument. Substitution gives the familiar stable form

$$
B(z,y)=[\max(0,z)-yz]+\ln(1+e^{-|z|}).
$$

**A shortcut for labels 0 and 1.** With $y=0$ the answer is $\operatorname{softplus}(z)$. With $y=1$ we can divide the argument of the logarithm by $e^z$.

$$
\begin{aligned}
B(z,1)&=\ln(1+e^z)-z\\
&=\ln(1+e^z)-\ln(e^z)\\
&=\ln[(1+e^z)/e^z]=\ln(1+e^{-z}).
\end{aligned}
$$

So we can simply choose argument $z$ for a zero label and $-z$ for a one label and evaluate softplus once. This shortcut uses labels that are exactly zero or one.

**The last few digits.** Many libraries provide a function called `log1p(t)` to compute $\ln(1+t)$ accurately even when directly forming $1+t$ rounds to one. NumPy’s `logaddexp(a, b)` computes $\ln(e^a+e^b)$ without first evaluating two potentially huge exponentials. Setting the first input to zero gives softplus. We will test both approaches against the hand calculations.

<!-- page -->

### 5.12 How does this compare with squared error?

Chapter 6 showed that squared error favors the mean. For a binary label with spam probability $q$, the expected label is $0(1-q)+1(q)=q$. Does squared error also reward the correct probability? Compute the expected squared loss $R_{\rm sq}(p)$ directly.

$$
\begin{aligned}
R_{\rm sq}(p)&=q(1-p)^2+(1-q)(0-p)^2\\
&=q(1-2p+p^2)+p^2-qp^2\\
&=q-2qp+p^2\\
&=p^2-2qp+q^2+q-q^2\\
&=(p-q)^2+q(1-q).
\end{aligned}
$$

The final term is independent of $p$, so the best $p$ is again $q$. When this squared error is used to score binary probabilities, its mean is commonly called the **Brier score**. Our convention uses the error on the positive-class probability once per row.

Why might training feel different? Compare the derivatives through the **same** sigmoid for one example. Let the squared penalty be $(p-y)^2$. Its probability derivative is $2(p-y)$. Multiply by the sigmoid derivative.

$$
\begin{aligned}
\frac{d}{dz}(p-y)^2&=2(p-y)p(1-p),\\
\frac{\partial B}{\partial z}&=p-y.
\end{aligned}
$$

At $p=0.01$ with $y=1$ the two score derivatives are

$$
\begin{aligned}
2(0.01-1)(0.01)(0.99)&=-0.019602,\\
0.01-1&=-0.99.
\end{aligned}
$$

Even if we compensate for the factor 2 by changing the learning rate, the remaining factor $p(1-p)$ depends on the current prediction. A single rescaling cannot make the two update rules identical for every example.

### And absolute error?

For $0\leq p\leq1$, expected absolute error is $q(1-p)+(1-q)p=q+(1-2q)p$. This is a straight line in $p$. When $q>1/2$ it falls toward $p=1$. When $q<1/2$ it rises away from $p=0$. At $q=1/2$ all predictions tie. MAE therefore targets a median of the binary labels. It cannot generally recover the underlying probability.

<!-- page -->

### 5.13 Derive a decision threshold from consequences

Call the cost of quarantining legitimate mail $C_{\rm FP}>0$. Call the cost of delivering spam $C_{\rm FN}>0$. Assume these penalties apply identically to all messages, correct actions cost zero and the model’s $p$ gives the conditional probability of spam for the current decision.

Delivering the message costs $C_{\rm FN}$ if the message is spam and zero otherwise. Its expected cost is $pC_{\rm FN}+(1-p)0=pC_{\rm FN}$. Quarantining it costs $C_{\rm FP}$ only if it is legitimate. Its expected cost is $(1-p)C_{\rm FP}$.

Quarantine on a tie. Then choose quarantine exactly when

$$
\begin{aligned}
(1-p)C_{\rm FP}&\leq pC_{\rm FN},\\
C_{\rm FP}-pC_{\rm FP}&\leq pC_{\rm FN},\\
C_{\rm FP}&\leq p(C_{\rm FN}+C_{\rm FP}),\\
p&\geq\frac{C_{\rm FP}}{C_{\rm FN}+C_{\rm FP}}.
\end{aligned}
$$

Dividing by the sum of two positive costs preserves the inequality. Equal costs yield a threshold of $1/2$. Our office uses four units for a false quarantine and one for a missed spam, giving $4/(1+4)=0.8$.

![Delivery cost rises as p and quarantine cost falls as four times one minus p. They meet at 0.8. Choose delivery to the left and quarantine from the tie onward.](figures/ch07-decision-cost.svg)

*Figure 7.3. At each probability take the action with the lower expected cost. At 0.75, delivery costs 0.75 in expectation and quarantine costs 1.*

The filter believes spam is more likely for the appointment message. It still delivers the message under these costs. There is no contradiction. The probability describes the uncertainty. The action accounts for the consequences of each possible mistake.

<!-- page -->

### 5.14 What if the probabilities are imperfect?

A cutoff derived from costs is only as useful as the probabilities and costs behind it. Suppose a folder contains 20 messages assigned a spam probability of 0.9. The model expects $20(0.9)=18$ spam messages. If a review finds only 12, the observed fraction is $12/20=0.6$.

For this group the model’s forecast gives expected costs of $0.9$ for delivery and $4(0.1)=0.4$ for quarantine. Based on the observed frequencies, the average costs would instead be $12/20=0.6$ for delivery and $4(8/20)=1.6$ for quarantine.

The discrepancy merits investigation. Twenty messages give a noisy estimate. The same check across larger groups and time periods can reveal a systematic gap between predictions and outcomes. A model can also match the overall spam fraction while failing within individual groups.

### Convert a probability cutoff into a score cutoff

The sigmoid is strictly increasing. For any threshold $0<\tau<1$, compare $p$ and $\tau$ by using the increasing log-odds transformation. Here is the algebra without assuming the conclusion.

$$
\begin{aligned}
\frac{e^z}{1+e^z}&\geq\tau,\\
e^z&\geq\tau(1+e^z),\\
(1-\tau)e^z&\geq\tau,\\
e^z&\geq\frac{\tau}{1-\tau},\\
z&\geq\ln\left(\frac{\tau}{1-\tau}\right).
\end{aligned}
$$

Both multipliers $1+e^z$ and $1-\tau$ are positive. The logarithm is increasing, so the last comparison has the same direction. For $\tau=0.8$, the score boundary is $\ln(0.8/0.2)=\ln4\approx1.3863$. For $\tau=0.5$ it is $\ln1=0$.

### A practical protocol

Use training labels to learn scores. Use separate **validation** labels to compare probability models and check candidate decisions under the stated costs. Keep a **test** set untouched until both the model and the decision rule are fixed. Changing a threshold after seeing its test cost turns that test set into another source of development feedback.

The mini project will carry out both choices. We will score the probabilities with BCE and the actions with the office’s costs. A model that improves the first number still has to earn its keep on the second.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — read a filter in both directions

A toy filter gives a message the score $z=\ln4$. Convert it to a spam probability, compute the loss for each possible label and decide what to do when false quarantines cost four times as much as missed spam.

**Find the odds.** Exponentiating the logit gives $e^z=e^{\ln4}=4$. The odds are four to one in favor of spam.

**Convert to probability.**

$$
p=\frac{e^z}{1+e^z}=\frac4{1+4}=\frac45=0.8.
$$

The probability of legitimate mail is $1-0.8=0.2$. The model makes these predictions before it sees the label.

**Score both possible outcomes.**

| Outcome | Probability on the true class | Loss in nats | Score derivative $p-y$ |
|:--|--:|--:|--:|
| Spam | 0.8 | $-\ln(0.8)\approx0.2231$ | $0.8-1=-0.2$ |
| Legitimate | 0.2 | $-\ln(0.2)\approx1.6094$ | $0.8-0=0.8$ |

A positive label would raise an independently adjustable score under gradient descent. A negative label would lower it. The requested correction has four times the magnitude in the second case.

**Compare actions.** Delivering costs $0.8(1)=0.8$ in expectation. Quarantining costs $(1-0.8)(4)=0.2(4)=0.8$. They tie, so our stated rule quarantines the message.

**Reverse the calculation.** Another message receives probability 0.2. Its odds are $0.2/0.8=1/4$. Its score is $\ln(1/4)=-\ln4$. Reversing the score exchanges the two probabilities. The corresponding costs are $0.2$ to deliver and $0.8(4)=3.2$ to quarantine. This message goes to the inbox.

> **A check with no calculator.** If the two possible one-row losses are $-\ln p$ and $-\ln(1-p)$, the second minus the first is $\ln p-\ln(1-p)=\ln[p/(1-p)]=z$. Here $1.6094-0.2231\approx1.3863$, the original score.

<!-- page -->

### Example 2 · Medium — one mistake versus four cautious forecasts

Two filters score the same four messages. Use 0.5 as the threshold in this example. The table lists the predicted probability of spam, followed by the probability assigned to the class the reviewer actually observed.

| Message | $y$ | Filter A | Filter B | A on truth | B on truth |
|:--|--:|--:|--:|--:|--:|
| 1 | 1 | 0.60 | 0.99 | 0.60 | 0.99 |
| 2 | 1 | 0.60 | 0.99 | 0.60 | 0.99 |
| 3 | 0 | 0.40 | 0.01 | 0.60 | 0.99 |
| 4 | 0 | 0.40 | 0.99 | 0.60 | 0.01 |

**First count decisions.** Filter A gets all four right. Filter B gets the last wrong. Their accuracies are $4/4=1$ and $3/4=0.75$.

**Now score the probabilities.** All four losses are identical for A. Three are identical for B.

$$
\begin{aligned}
L_A&=\frac{-4\ln(0.60)}4=-\ln(0.60)\approx0.510826,\\
L_B&=\frac{-3\ln(0.99)-\ln(0.01)}{4}\\
&\approx\frac{3(0.010050)+4.605170}{4}\\
&\approx1.158830.
\end{aligned}
$$

**Change only the fourth forecast.** Suppose B gives the last message a spam probability of 0.60 instead of 0.99. It still makes the same wrong decision. But the probability of the true class rises from 0.01 to $1-0.60=0.40$.

$$
\begin{aligned}
L_{B,\rm revised}
&=\frac{-3\ln(0.99)-\ln(0.40)}{4}\\
&\approx\frac{3(0.010050)+0.916291}{4}
\approx0.236610.
\end{aligned}
$$

The revised B has lower BCE than A and lower accuracy than A. Nothing about the three correct decisions changed. The fourth case now carries a much smaller penalty. Whether you prefer A or B depends on what the system will use the forecasts for.

**A second check.** The increase in B’s true-class probability on that one row is a factor of 40. Its mean loss should fall by $\ln(40)/4\approx0.922220$. Indeed, $1.158830-0.236610=0.922220$.

<!-- page -->

### Example 3 · Medium — correct the appointment message

Suppose a trained model has parameters $b=-2\ln3$, $w=\ln3$ and $v=3\ln3$. We will derive these values from data in Example 4. The subject omits “offer” and the sender is absent from the address book. Thus $x=0$ and $u=1$.

**Forward calculation.** Substitute the features.

$$
\begin{aligned}
z&=-2\ln3+(\ln3)(0)+(3\ln3)(1)=\ln3,\\
p&=\frac{e^{\ln3}}{1+e^{\ln3}}=\frac34=0.75.
\end{aligned}
$$

The office threshold is 0.8, so the message is delivered. The reviewer confirms that it is legitimate, $y=0$. The decision was correct, yet the probability assigned to the true outcome was only $1-0.75=0.25$. The loss is $-\ln(0.25)=\ln4\approx1.386294$.

**Differentiate.** With just this row in the batch, $d=p-y=0.75-0=0.75$. Hence

$$
(g_b,g_w,g_v)=d(1,x,u)=0.75(1,0,1)=(0.75,0,0.75).
$$

**Update once.** Take a hypothetical training step with $\eta=0.2$. All three derivatives were computed at the old values.

$$
\begin{aligned}
b_{\rm new}&=-2\ln3-0.2(0.75)=-2\ln3-0.15,\\
w_{\rm new}&=\ln3-0.2(0)=\ln3,\\
v_{\rm new}&=3\ln3-0.2(0.75)=3\ln3-0.15.
\end{aligned}
$$

**Recompute the score.** Both active parameters changed, so their combined effect is twice the change to the intercept.

$$
\begin{aligned}
z_{\rm new}&=b_{\rm new}+v_{\rm new}=\ln3-0.30\approx0.798612,\\
p_{\rm new}&=1/(1+e^{-0.798612})\approx0.689678,\\
B(z_{\rm new},0)&=-\ln(1-0.689678)\approx1.17014.
\end{aligned}
$$

The single-message loss fell. Other messages with $u=1$ also see their scores fall by 0.30. Messages with $u=0$ see them fall by 0.15 because the intercept is shared. This calculation illustrates an update on one training example. We will start fresh for the next fit.

<!-- page -->

### Example 4 · Hard — recover three parameters from 28 messages

Here is the full synthetic training set in grouped form. A group contains different messages sharing the same two feature values. Within each group the model has to issue the same probability.

| Group | $x$ | $u$ | Messages $m$ | Spam $s$ | Legitimate $m-s$ |
|:--|--:|--:|--:|--:|--:|
| A | 0 | 0 | 10 | 1 | 9 |
| B | 1 | 0 | 4 | 1 | 3 |
| C | 0 | 1 | 4 | 3 | 1 |
| D | 1 | 1 | 10 | 9 | 1 |
| Total | | | 28 | 14 | 14 |

**Step 1. Solve each group separately.** The best probability is its spam fraction $s/m$. The odds are $s/(m-s)$. Take natural logs.

| Group | Best $p$ | Odds | Best logit |
|:--|:--|:--|:--|
| A | $1/10=0.10$ | $1/9$ | $-\ln9=-2\ln3$ |
| B | $1/4=0.25$ | $1/3$ | $-\ln3$ |
| C | $3/4=0.75$ | $3$ | $\ln3$ |
| D | $9/10=0.90$ | $9$ | $2\ln3$ |

**Step 2. Fit the first three groups.** For A, both features are zero, so $b=-2\ln3$. For B only $x=1$. For C only $u=1$. Subtract the intercept from their required scores.

$$
\begin{aligned}
b+w&=-\ln3,& w&=-\ln3-(-2\ln3)=\ln3,\\
b+v&=\ln3,& v&=\ln3-(-2\ln3)=3\ln3.
\end{aligned}
$$

**Step 3. Test the remaining constraint.** There are four desired scores and only three parameters. Group D must take whatever the fitted model gives it.

$$
b+w+v=-2\ln3+\ln3+3\ln3=2\ln3.
$$

This agrees with D’s own optimum. Every group simultaneously attains its lowest possible loss. A weighted sum of those losses cannot be lowered by any other line of scores. Moreover, each group has both labels, so each preferred logit is unique. Matching A, B and C already forces all three parameters. Hence the joint fit is unique.

<!-- page -->

### Example 4 continued · Calculate the first training step

Hide the preceding answer. Start with $(b,w,v)=(0,0,0)$. Every score equals zero, every probability equals $1/2$ and every single-message loss is $\ln2$. The training mean starts at approximately 0.693147.

For a group with $m$ messages and $s$ spam, the **sum** of its score derivatives is $s(p-1)+(m-s)p=mp-s$. Denote that sum by $D$. Multiply by each feature to obtain its two weight contributions.

| Group | $m$ | $s$ | $D=0.5m-s$ | $xD$ | $uD$ |
|:--|--:|--:|--:|--:|--:|
| A | 10 | 1 | 4 | 0 | 0 |
| B | 4 | 1 | 1 | 1 | 0 |
| C | 4 | 3 | $-1$ | 0 | $-1$ |
| D | 10 | 9 | $-4$ | $-4$ | $-4$ |
| Total | 28 | 14 | 0 | $-3$ | $-5$ |

Divide by the number of messages. With $\eta=1$ the first update gives

$$
\begin{aligned}
(g_b,g_w,g_v)&=(0,-3/28,-5/28),\\
(b_1,w_1,v_1)&=(0,0,0)-(0,-3/28,-5/28)\\
&=(0,3/28,5/28).
\end{aligned}
$$

Now compute the four logits and probabilities at those settings.

| Group | Updated score | Updated probability |
|:--|:--|:--|
| A | $0$ | $1/2=0.500000$ |
| B | $3/28$ | $1/(1+e^{-3/28})\approx0.526760$ |
| C | $5/28$ | $1/(1+e^{-5/28})\approx0.544525$ |
| D | $8/28$ | $1/(1+e^{-8/28})\approx0.570947$ |

Why did the intercept stay at zero even though its final value is negative? Initially there are 14 spam messages and the predicted probabilities sum to $28(0.5)=14$. After the first step, using the rounded probabilities, the sum is

$$
10(0.5)+4(0.526760)+4(0.544525)+10(0.570947)
\approx14.99461.
$$

The next intercept derivative is approximately $(14.99461-14)/28=0.03552$. The next descent step will reduce the intercept. A zero component in one step need not stay zero when other weights move.

<!-- page -->

### Example 4 continued · Check the losses before running code

For a group with score $z$, $s$ spam and $m-s$ legitimate messages, its total loss is $sB(z,1)+(m-s)B(z,0)$. Use the scores from the first update. The logarithms below are rounded to six decimals.

| Group | Loss on one spam | Loss on one legitimate | Total for group |
|:--|--:|--:|:--|
| A | 0.693147 | 0.693147 | $10(0.693147)$ |
| B | 0.641010 | 0.748153 | $0.641010+3(0.748153)$ |
| C | 0.607842 | 0.786414 | $3(0.607842)+0.786414$ |
| D | 0.560460 | 0.846174 | $9(0.560460)+0.846174$ |

For example, group B’s spam penalty is $\ln(1+e^{-3/28})\approx0.641010$. Its legitimate penalty is $\ln(1+e^{3/28})\approx0.748153$. Add the four totals and divide by 28.

$$
L_1\approx\frac{6.931470+2.885469+2.609940+5.890314}{28}
\approx0.654185.
$$

**At the exact fit**, A has probability 0.1 and D has probability 0.9. They have reversed label counts, so their total losses are identical. B and C are another reversed pair.

$$
\begin{aligned}
L_{\rm A,total}=L_{\rm D,total}
&=-\ln(0.1)-9\ln(0.9)\\
&\approx2.302585+9(0.105361)\approx3.25083,\\
L_{\rm B,total}=L_{\rm C,total}
&=-\ln(0.25)-3\ln(0.75)\\
&\approx1.386294+3(0.287682)\approx2.24934.
\end{aligned}
$$

Using the unrounded logs gives the full minimum

$$
L_*=\frac{2[-\ln(0.1)-9\ln(0.9)]+2[-\ln(0.25)-3\ln(0.75)]}{28}
\approx0.392869.
$$

The loss cannot reach zero. A has nine legitimate emails and one spam with identical visible features. The model must place some probability on both outcomes. Adding more training steps cannot recover information missing from the inputs.

<!-- page -->

### Example 5 · Hard — a probability that rounds to one

Two messages receive the identical logit $z=1000$. The first is spam and the second legitimate. In ordinary floating-point arithmetic, which represents numbers with a limited number of digits, the computed sigmoid will round to 1. What score should we report?

**Handle the two labels separately.** From Section 5.11, the positive label uses the negative score inside softplus. The negative label uses the positive score. Let $r=\ln(1+e^{-1000})$.

$$
\begin{aligned}
B(1000,1)&=\ln(1+e^{-1000})=r,\\
B(1000,0)&=\ln(1+e^{1000})\\
&=\ln[e^{1000}(1+e^{-1000})]=1000+r.
\end{aligned}
$$

The true $r$ is positive but tiny. In 64-bit calculations it rounds to zero. The mean loss is

$$
\frac{r+(1000+r)}{2}=\frac{1000+2r}{2}=500+r\approx500.
$$

**Differentiate the shared score.** The sum of the two score derivatives is $(p-1)+(p-0)=2p-1$. Divide by two to obtain $p-1/2\approx0.5$. A descent step will lower the shared score. The exact group optimum is $p=1/2$ because one of two messages is spam, which requires $z=0$.

**Why not force the probability away from one?** A common shortcut replaces the rounded probability by $1-10^{-7}$. For the legitimate message this changes its assigned true-class probability to $10^{-7}$. Its penalty becomes

$$
-\ln(10^{-7})=7\ln10\approx16.1181.
$$

The correct penalty is approximately 1,000. The shortcut changes the question by imposing a ceiling on the penalty. A score of 100 and a score of 1,000 can then receive the very same penalty for a wrong prediction.

> **Numerical target.** A correct implementation should return finite losses close to 0 and 1,000 for these two rows, and a mean near 500. Reversing the signs of both scores and exchanging the labels must give the same results.

<!-- page -->

## 7. Python · Build and test the filter

### 7.1 NumPy from scratch · A safe sigmoid

Run the Python blocks in order in one notebook or file. In a fresh Python environment, `python -m pip install numpy torch` installs both libraries. The examples were tested on a CPU with Python 3.12.14, NumPy 2.3.5 and PyTorch 2.16.0. All messages are represented by small synthetic arrays.

A NumPy **array** stores numerical entries in a specified arrangement called its **shape**. We use `float64`, a format with 64 binary digits for each number, and reject infinities and undefined numerical values with `isfinite`.

The expression `1 / (1 + np.exp(-z))` can overflow for large negative $z$. Instead, compute $t=e^{-|z|}$, which lies between zero and one. For nonnegative $z$, $t=e^{-z}$ and the answer is $1/(1+t)$. For negative $z$, $t=e^z$ and the answer is $t/(1+t)$. Both branches are safe to evaluate.

```python
import numpy as np

def sigmoid(z):
    z = np.asarray(z, dtype=np.float64)
    if not np.isfinite(z).all():
        raise ValueError("Logits must be finite")
    t = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + t), t / (1 + t))

clicks = np.arange(-2, 3)
scores = clicks * np.log(3.0)
prob = sigmoid(scores)
np.testing.assert_allclose(prob, [0.1, 0.25, 0.5, 0.75, 0.9])
np.testing.assert_allclose(sigmoid(-scores), 1 - prob)
print(prob.round(3).tolist())

with np.errstate(over="raise", invalid="raise"):
    print(sigmoid([-1000, 0, 1000]).tolist())
```

Expected output

```text
[0.1, 0.25, 0.5, 0.75, 0.9]
[0.0, 0.5, 1.0]
```

`np.where` selects entries according to a condition. Python evaluates both candidate arrays before that selection. Putting an unsafe exponential in either branch could still overflow. Here `errstate` asks NumPy to raise an exception for an overflow or an invalid operation. The rounded endpoints in the second line explain why we will keep the original scores for the loss.

<!-- page -->

### 7.2 NumPy · Stable BCE and its score derivative

Implement the two hard-label cases of Section 5.11. A **hard label** is exactly zero or one. This function expects one score per label and returns the separate losses and their derivatives with respect to the separate scores. We will divide by the number of messages when computing the derivative of the mean.

```python
def binary_rows(z, y):
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if z.ndim != 1 or z.shape != y.shape or z.size == 0:
        raise ValueError("Need two aligned, nonempty vectors")
    if not np.isfinite(z).all() or not np.isin(y, [0, 1]).all():
        raise ValueError("Need finite scores and binary labels")

    a = np.where(y == 1, -z, z)
    losses = np.maximum(a, 0) + np.log1p(np.exp(-np.abs(a)))
    d = np.where(y == 1, -sigmoid(-z), sigmoid(z))
    return losses, d

z_check = np.array([1000., 1000., -1000., -1000., 0., 0.])
y_check = np.array([1., 0., 0., 1., 0., 1.])
with np.errstate(over="raise", divide="raise", invalid="raise"):
    values, slopes = binary_rows(z_check, y_check)
np.testing.assert_allclose(values[:4], [0, 1000, 0, 1000])
np.testing.assert_allclose(values[4:], np.log(2))
np.testing.assert_allclose(slopes, [0, 1, 0, -1, 0.5, -0.5])
np.testing.assert_allclose(values[:2].mean(), 500)
print(values.round(6).tolist())
```

Expected output

```text
[0.0, 1000.0, 0.0, 1000.0, 0.693147, 0.693147]
```

**Why write the derivative this way?** For $y=0$ it is $p=\sigma(z)$. For $y=1$ it is $p-1=-(1-p)=-\sigma(-z)$. The latter expression avoids subtracting one from a rounded probability extremely close to one. At $z=40$, a direct subtraction in 64-bit arithmetic can give zero even though $-\sigma(-40)\approx-4.25\times10^{-18}$ is still representable.

The test also checks both labels at $z=0$. A stable implementation needs the right slope at the center as well as finite numbers at both extremes.

<!-- page -->

### 7.3 NumPy · Construct the training table

We store four pairs of feature values. Entry $j$ of `counts` gives the number of distinct messages in pattern $j$. Entry $j$ of `spam` gives the number labeled 1. The array `A` is the **design matrix**, the table whose columns supply the intercept input 1, the word indicator and the unfamiliar-sender indicator.

```python
patterns = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])

def messages(counts, spam):
    counts = np.asarray(counts)
    spam = np.asarray(spam)
    for values in [counts, spam]:
        if values.shape != (4,) or values.dtype.kind != "i":
            raise ValueError("Expected four signed integer counts")
    if (counts < 0).any() or counts.sum() == 0:
        raise ValueError("Invalid group sizes")
    if (spam < 0).any() or (spam > counts).any():
        raise ValueError("Spam count outside group size")

    features = np.repeat(patterns, counts, axis=0)
    y = np.concatenate([
        np.arange(m) < s for m, s in zip(counts, spam)
    ]).astype(np.float64)
    A = np.column_stack([np.ones(len(y)), features])
    return A, y

A, y = messages([10, 4, 4, 10], [1, 1, 3, 9])
print(A.shape, y.shape, int(y.sum()))
print(A[[0, 10, 14, 18]].astype(int).tolist())
```

Expected output

```text
(28, 3) (28,) 14
[[1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1]]
```

The type code `i` identifies signed integer arrays, the ordinary choice here for small counts. `np.repeat` duplicates each feature pattern down the rows. In a group of size $m$ with $s$ spam, the comparison `np.arange(m) < s` marks the first $s$ positions as true. Converting those values to numbers gives ones and zeros. `np.concatenate` joins the groups and `np.column_stack` adds the leading ones.

Ordering the labels this way makes the example easy to inspect. We use one full batch of all messages per update, so order has no mathematical effect on the gradient. The row number is never used as an input.

<!-- page -->

### 7.4 NumPy · Differentiate and check both signs

For a parameter vector `theta`, `A @ theta` computes the 28 scores. The operation `A.T @ d` multiplies each row’s score derivative by its three inputs and adds the results. Divide once by the number of labels.

```python
def loss_gradient(A, y, theta):
    A = np.asarray(A, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    if A.ndim != 2 or theta.shape != (A.shape[1],):
        raise ValueError("One parameter per column")
    if not np.isfinite(A).all():
        raise ValueError("Features must be finite")
    losses, d = binary_rows(A @ theta, y)
    return losses.mean(), (A.T @ d) / len(d)

start = np.zeros(3)
loss0, g0 = loss_gradient(A, y, start)
np.testing.assert_allclose(g0, [0, -3/28, -5/28])
theta1 = start - g0
loss1, _ = loss_gradient(A, y, theta1)
print(round(float(loss0), 6), round(float(loss1), 6))
```

Expected output

```text
0.693147 0.654185
```

A **central difference** estimates a derivative from scores evaluated a small distance $h$ above and below a parameter value. Divide the difference of the two costs by the distance $2h$. Check a point away from zero with an independent formula using `logaddexp`.

```python
def other_loss(theta):
    z = A @ theta
    return np.logaddexp(0, np.where(y == 1, -z, z)).mean()

trial = np.array([-0.8, 0.4, 1.3])
_, analytic = loss_gradient(A, y, trial)
h = 1e-5
for j in range(3):
    step = np.zeros(3)
    step[j] = h
    diff = other_loss(trial + step) - other_loss(trial - step)
    np.testing.assert_allclose(diff / (2*h), analytic[j],
                               atol=1e-9, rtol=0)
```

The tolerance `atol=1e-9` permits an absolute discrepancy of one billionth and `rtol=0` turns off additional relative tolerance. A second formula helps catch a sign mistake shared by the scores and derivatives in the first implementation.

<!-- page -->

### 7.5 NumPy · Run the full training loop

Start with a zero for each parameter and use a learning rate of one. Save the parameter vector before training and after each step. Each **checkpoint** is a copy of the parameters at one moment. This notebook keeps all 2,001 vectors because each contains just three numbers.

```python
def fit_np(A, y, rate=1.0, steps=2000):
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Need a positive integer step count")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Need a finite positive rate")
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[1] == 0:
        raise ValueError("Need a matrix with input columns")
    theta = np.zeros(A.shape[1])
    saved = [theta.copy()]
    for _ in range(steps):
        _, grad = loss_gradient(A, y, theta)
        theta -= rate * grad
        if not np.isfinite(theta).all():
            raise FloatingPointError("Nonfinite update")
        saved.append(theta.copy())
    return np.stack(saved)

path = fit_np(A, y)
for k in [0, 1, 10, 100, 500, 2000]:
    value, _ = loss_gradient(A, y, path[k])
    print(f"{k:4} {value:.6f}", path[k].round(5).tolist())
```

Rows show completed updates, mean BCE and the three parameters in the order $b,w,v$.

```text
   0 0.693147 [0.0, 0.0, 0.0]
   1 0.654185 [0.0, 0.10714, 0.17857]
  10 0.510172 [-0.53744, 0.48591, 1.09771]
 100 0.393698 [-2.0251, 1.01295, 3.09486]
 500 0.392869 [-2.19718, 1.09857, 3.2958]
2000 0.392869 [-2.19722, 1.09861, 3.29584]
```

The training loss rounds to the same six decimals after 500 and 2,000 updates. The parameters still move. Check the exact solution from Example 4.

```python
optimum = np.log(3.0) * np.array([-2., 1., 3.])
np.testing.assert_allclose(path[1], theta1)
np.testing.assert_allclose(path[-1], optimum, atol=1e-10, rtol=0)
_, final_g = loss_gradient(A, y, path[-1])
np.testing.assert_allclose(final_g, 0, atol=1e-12)
```

The training function never received the formula for the optimum. The check comes after training. A different table or feature scale may require a different rate and step count.

<!-- page -->

### 7.6 NumPy · Separate prediction from action

For an incoming message, use its two feature values to form the same three columns as the training table. Keep the score, probability and action separate. We can inspect them for the four possible input patterns in one pass.

```python
def classify(A, theta, threshold):
    A, theta = np.asarray(A), np.asarray(theta)
    if A.ndim != 2 or theta.shape != (A.shape[1],):
        raise ValueError("One parameter per column")
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between zero and one")
    z = A @ theta
    p = sigmoid(z)
    return z, p, (p >= threshold).astype(int)

four = np.column_stack([np.ones(4), patterns])
z4, p4, action = classify(four, path[-1], 0.8)
print(z4.round(4).tolist())
print(p4.round(4).tolist())
print(action.tolist())
np.testing.assert_allclose(p4, [0.1, 0.25, 0.75, 0.9])
np.testing.assert_array_equal(action, z4 >= np.log(4))
```

Expected output

```text
[-2.1972, -1.0986, 1.0986, 2.1972]
[0.1, 0.25, 0.75, 0.9]
[0, 0, 0, 1]
```

The third row is the appointment message. Its score is approximately 1.0986. Its probability is 0.75 and its action is 0, deliver. Lowering the threshold to 0.5 would change that action while leaving the probability unchanged.

### Reproduce the correction in Example 3

For this check treat the example as a separate training message. The slice `four[2:3]` selects a one-row matrix. The expression `four[2]` would remove the row dimension.

```python
appointment = four[2:3]
legitimate = np.array([0.])
old, g = loss_gradient(appointment, legitimate, optimum)
updated = optimum - 0.2*g
new, _ = loss_gradient(appointment, legitimate, updated)
np.testing.assert_allclose(g, [0.75, 0, 0.75])
np.testing.assert_allclose([old, new], [np.log(4), 1.1701433865])
print(round(float(sigmoid(appointment @ updated)[0]), 6))
```

The updated probability is `0.689678`. We left the original training history unchanged. The example shows the effect of a correction and is separate from fitting or selecting the model in the project.

<!-- page -->

### 7.7 PyTorch from scratch · Keep the calculation in logits

A PyTorch **tensor** is an array whose operations can be recorded for differentiation. **Automatic differentiation** combines the derivatives of the recorded operations by the chain rule. We will write the formula for BCE ourselves, then let PyTorch check its derivative against the one we computed in NumPy.

Use CPU tensors with the same 64-bit floating-point type throughout. `torch.logaddexp(s, t)` calculates $\ln(e^s+e^t)$, so setting $s=0$ and $t=-z$ gives $\ln(1+e^{-z})$. Negating and exponentiating gives $\exp[-\ln(1+e^{-z})]=1/(1+e^{-z})$, the sigmoid.

```python
import torch
import torch.nn.functional as F

dtype = torch.float64

def sigmoid_tensor(z):
    zeros = torch.zeros_like(z)
    return torch.exp(-torch.logaddexp(zeros, -z))

def bce_tensor(z, y):
    if z.ndim != 1 or z.shape != y.shape or z.numel() == 0:
        raise ValueError("Need two aligned, nonempty vectors")
    if not torch.isfinite(z).all() or not ((y == 0) | (y == 1)).all():
        raise ValueError("Need finite scores and binary labels")
    a = torch.where(y == 1, -z, z)
    return torch.logaddexp(torch.zeros_like(a), a)

tz = torch.tensor(z_check, dtype=dtype, requires_grad=True)
ty = torch.tensor(y_check, dtype=dtype)
row_cost = bce_tensor(tz, ty)
row_cost.sum().backward()
torch.testing.assert_close(sigmoid_tensor(tz), torch.sigmoid(tz))
np.testing.assert_allclose(row_cost.detach().numpy(), values)
np.testing.assert_allclose(tz.grad.numpy(), slopes)
print(tz.grad.tolist())
```

Expected output

```text
[0.0, 1.0, 0.0, -1.0, 0.5, -0.5]
```

`requires_grad=True` marks the scores for differentiation. The call to `backward()` works from the scalar sum back to the scores. Each score affects only its own row, so the resulting `.grad` contains the six separate derivatives. Using a mean would divide each by six. `detach()` separates a tensor from the differentiation record for our numerical comparison.

<!-- page -->

### 7.8 PyTorch · Check the library function at the joins and extremes

The library routine `binary_cross_entropy_with_logits` takes scores and floating-point targets. It combines the sigmoid and the logarithmic loss. Passing `reduction="none"` asks it to return one value per message. The default `"mean"` averages those values.

Test both possible labels at every score in a small grid. We deliberately include the central score of zero, where the expected derivatives are $+1/2$ for legitimate mail and $-1/2$ for spam.

```python
grid = torch.tensor([-1000., -40., -2., 0., 2., 40., 1000.],
                    dtype=dtype)
for label in (0., 1.):
    z = grid.clone().requires_grad_()
    target = torch.full_like(z, label)
    handmade = bce_tensor(z, target)
    library = F.binary_cross_entropy_with_logits(
        z, target, reduction="none")
    g_hand, = torch.autograd.grad(handmade.sum(), z)
    g_lib, = torch.autograd.grad(library.sum(), z)
    torch.testing.assert_close(handmade, library,
                               atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(g_hand, g_lib,
                               atol=1e-14, rtol=1e-14)
    assert g_lib[3].item() == 0.5 - label
    assert torch.isfinite(library).all()
    print(int(label), library[[0, 3, 6]].tolist())
```

Expected output

```text
0 [0.0, 0.6931471805599453, 1000.0]
1 [1000.0, 0.6931471805599453, 0.0]
```

`torch.autograd.grad` returns the requested derivatives directly. The comma on the left unpacks the one returned tensor. `clone()` gives each pass an independent input. `full_like` fills a new tensor with the requested label. Tiny differences such as rounding a cost of $4.25\times10^{-18}$ to zero fall within the stated absolute tolerance.

**Why test zero?** The formula using a maximum and an absolute value in Section 5.11 is correct for the cost. Its pieces have corners at zero even though their sum is differentiable. Implementations that choose different derivatives at those corners can produce an incorrect combined gradient. The log-sum form above and the built-in routine both pass the test at zero. We will use the built-in routine for training.

<!-- page -->

### 7.9 PyTorch · Follow a derivative through all three weights

Convert the design matrix and labels into tensors. Keep the labels as floating-point values even though their numerical values are 0 and 1. The library expects its target and logit tensors to have identical shapes.

```python
tA = torch.tensor(A, dtype=dtype)
train_y = torch.tensor(y, dtype=dtype)
weights = torch.zeros(tA.shape[1], dtype=dtype,
                      requires_grad=True)
logits = tA @ weights
loss = F.binary_cross_entropy_with_logits(logits, train_y)
loss.backward()
print(round(loss.item(), 6))
print(weights.grad.numpy().round(6).tolist())
np.testing.assert_allclose(weights.grad.numpy(), g0, atol=1e-14)

with torch.no_grad():
    weights -= weights.grad
    new_logits = tA @ weights
    check = F.binary_cross_entropy_with_logits(new_logits, train_y)
np.testing.assert_allclose(weights.detach().numpy(), theta1, atol=1e-14)
np.testing.assert_allclose(check.item(), loss1)
print(round(check.item(), 6))
```

Expected output

```text
0.693147
[0.0, -0.107143, -0.178571]
0.654185
```

The first entry is zero in exact arithmetic because the original model expects 14 spam emails and there are 14 in the training data. PyTorch may leave a rounding error near zero. The absolute tolerance of $10^{-14}$ covers it. The negative weight derivatives raise both weights in this update.

The block `torch.no_grad()` disables the recording of operations for automatic differentiation. We want to change the parameters and read a score inside this block. The next training step will build a fresh record from the new parameters.

### Trace one row back through the matrix

Look at group C. Its feature row is $[1,0,1]$. At the initial score, each of its three spam labels contributes $-0.5$ and its one legitimate label contributes $+0.5$. The group sum is $3(-0.5)+0.5=-1$. Multiplying by the row and dividing by the batch size gives $[-1/28,0,-1/28]$.

The intercept contributions of all four groups cancel at this step. The different feature patterns stop the weight contributions from canceling. This is the matrix calculation PyTorch performed when `loss.backward()` reached the multiplication `tA @ weights`.

<!-- page -->

### 7.10 PyTorch · Check every step against NumPy

Train a fresh model. Use one CPU thread for these tiny matrix operations during the comparison. The code restores the previous setting afterward. The loop takes one full-batch step per iteration. Its inputs are the same numerical arrays used by `fit_np`.

```python
def fit_torch(A, y, rate=1.0, steps=2000):
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("Need a positive integer step count")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Need a finite positive rate")
    X = torch.tensor(A, dtype=dtype)
    target = torch.tensor(y, dtype=dtype)
    if X.ndim != 2 or X.shape[1] == 0 or not torch.isfinite(X).all():
        raise ValueError("Need a finite matrix with input columns")
    theta = torch.zeros(X.shape[1], dtype=dtype, requires_grad=True)
    bce_tensor(X @ theta, target)  # Validate shape and labels.
    saved = [theta.detach().clone()]
    for _ in range(steps):
        theta.grad = None
        z = X @ theta
        loss = F.binary_cross_entropy_with_logits(z, target)
        loss.backward()
        with torch.no_grad():
            theta -= rate * theta.grad
            if not torch.isfinite(theta).all():
                raise FloatingPointError("Nonfinite update")
            saved.append(theta.clone())
    return torch.stack(saved).numpy()

old_threads = torch.get_num_threads()
try:
    torch.set_num_threads(1)
    torch_path = fit_torch(A, y)
finally:
    torch.set_num_threads(old_threads)

np.testing.assert_allclose(torch_path, path, rtol=0, atol=1e-12)
np.testing.assert_allclose(torch_path[-1], optimum, atol=1e-10)
print(torch_path.shape, torch_path[-1].round(6).tolist())
```

Expected output

```text
(2001, 3) [-2.197225, 1.098612, 3.295837]
```

Each call to `backward()` adds to any existing gradients. Clearing `theta.grad` before computing the next loss prevents accidental accumulation. The saved copies preserve the initial parameters and each update. The first comparison checks every entry of both histories. The second checks the endpoint against the hand calculation in Example 4.

<!-- page -->

### 7.11 What happens if we apply the sigmoid twice?

The function `binary_cross_entropy_with_logits` interprets its first argument as an unrestricted score. Suppose a program calculates the probability first and then passes that probability to this function. The effective prediction is now $\sigma(\sigma(z))$.

For $z=\ln3$ the intended probability is $0.75$. The incorrect input produces

$$
\sigma(0.75)=\frac{1}{1+e^{-0.75}}\approx0.679179.
$$

At any finite $z$, the first sigmoid lies between 0 and 1. Since the second sigmoid is increasing, the effective probability lies between $\sigma(0)=0.5$ and $\sigma(1)\approx0.731059$. The broken model can never assign an effective spam probability below one half, however negative its original score becomes.

```python
z = torch.tensor([-np.log(3.), np.log(3.)], dtype=dtype)
target = torch.tensor([0., 1.], dtype=dtype)
once = torch.sigmoid(z)
twice = torch.sigmoid(once)
right = F.binary_cross_entropy_with_logits(z, target)
wrong = F.binary_cross_entropy_with_logits(once, target)
print(once.tolist())
print(twice.numpy().round(6).tolist())
print(round(right.item(), 6), round(wrong.item(), 6))
np.testing.assert_allclose(right.item(), -np.log(0.75))
assert wrong > right
```

The intended probabilities are 0.25 and 0.75. The extra sigmoid changes them to approximately 0.562177 and 0.679179. The first example now favors the wrong class. The mean loss rises from about 0.288 to about 0.606 nats.

### Two interfaces, two distinct inputs

| Function | Input it expects |
|:--|:--|
| `F.binary_cross_entropy_with_logits` | Raw scores such as $-\ln3$ and $\ln3$ |
| `F.binary_cross_entropy` | Probabilities such as 0.25 and 0.75 |
| `torch.sigmoid` | Raw scores to convert for reporting |

When the model produces logits, keep them for training. Convert them to probabilities for interpretation or a probability threshold. Passing already rounded probabilities to a probability-based loss can discard distinctions between very confident scores, as Example 5 showed.

<!-- page -->

## 8. Common mistakes

### Confusing a score, a probability and an action

**Thresholding logits at 0.5.** A logit of zero gives probability 0.5. A logit of 0.5 gives $1/(1+e^{-0.5})\approx0.6225$. Convert the desired probability threshold to log-odds or compare probabilities directly. State how ties are handled.

**Using rounded predictions during training.** A decision that stays at zero until a cutoff and then jumps to one has zero derivative away from its jump. It loses the information that a forecast of 0.49 is closer to a probability threshold of 0.5 than 0.01 is. Keep rounding and thresholding in the reporting step.

**Reading a weight as a probability increase.** A weight of $\ln3$ triples the odds when the corresponding feature rises by one unit with all others fixed. It adds 15 percentage points to a starting probability of 0.10 and 25 points to a starting probability of 0.50.

### Getting a plausible number from the wrong calculation

**Applying sigmoid twice.** Feed raw logits to a logits-based loss. Test the two labels at score zero. Each loss should be $\ln2$ and the respective score derivatives for labels 0 and 1 should be $+0.5$ and $-0.5$.

**Reversing the class convention.** If the positive label means legitimate mail in your input file, a high score may have exactly the opposite interpretation to the one intended. Verify a few labeled records and name the positive class in every report.

**Using incompatible shapes.** A vector of shape `(n,)` and a column of shape `(n, 1)` can be expanded to a table of shape `(n, n)` during subtraction. This automatic expansion is called **broadcasting**. Check that scores and labels have the same shape before doing arithmetic.

**Dividing by the number of rows twice.** The derivative of a mean loss already contains a factor of $1/n$. A second division quietly reduces the step size. Conversely, an unweighted average of group means changes the importance of the messages when group sizes differ.

### Trusting the wrong check

**Treating accuracy as a probability test.** Moving a forecast from 0.6 to 0.99 need not change the action. Its log loss can change considerably. Report a probability score alongside the decision cost when both matter.

**Tuning on the final mailbox.** Use validation labels for comparing models and thresholds. Once the test labels influence a decision, they have become development data. Keep a fresh assessment for the revised system.

<!-- page -->

## 9. Ten exercises

Use natural logarithms and mean BCE unless a question asks for a sum. Class 1 means spam. Quarantine when the predicted probability is at least the stated threshold. Keep unrounded intermediate values. The [full solutions](#solutions-to-the-ten-exercises) appear after the mini project.

### Easy · Translate and score

**1. One new feature.** A message starts at spam probability 0.20. A feature adds $\ln6$ to the logit. Calculate the original odds and logit, the new odds, the new probability and the change in probability. Give the actions before and after at thresholds 0.5 and 0.8.

**2. The two losses of one logit.** A model outputs $z=-\ln4$. Work out the probabilities of spam and legitimate mail. Compute the loss and score derivative for each possible label. Verify that the loss for label 0 minus the loss for label 1 gives the original logit. Explain the direction of a descent step when the message really is spam.

**3. Three messages.** A filter gives probabilities $[0.8,0.4,0.2]$ and the reviewer gives labels $[1,0,1]$. Write down the probabilities assigned to the three observed outcomes. Compute mean BCE. Then report the decisions, accuracy and total cost at thresholds 0.5 and 0.3. A false positive costs four units and a false negative costs one. Which quantities change when the threshold changes?

### Medium · Derive and debug

**4. Take one step.** A different filter uses $z=b+wx$ on a scalar feature that can be negative. The inputs are $[-1,0,1]$ and the labels are $[0,0,1]$. Start at $(b,w)=(0,0)$. Compute the initial BCE and gradient, then take a single simultaneous step with $\eta=0.6$. Report the new logits and mean BCE. What accuracy does the new model reach at threshold 0.5?

**5. Two mailboxes, one model.** The same message has $p=0.85$ in two offices. In the first, a false quarantine costs nine units and a missed spam costs one. In the second the costs are two and three respectively. Derive each probability cutoff and corresponding logit cutoff. Calculate both expected action costs in each office and state what to do.

**6. A constant probability.** Eight messages have identical visible features. Two are spam. Derive the best constant probability and score. Calculate the minimum mean BCE, compare it with predicting 0.5 and calculate the derivative with respect to a shared score at $z=0$. Why can the resulting model attain its minimum loss without getting every message right?

<!-- page -->

### Medium continued · Protect a calculation

**7. An extreme score.** The label is 0 and the score is 80. Show how to calculate the loss using only a nonpositive exponent. Find its score derivative to at least four decimal places. Repeat for the same score with label 1. Why can a test on the wrong label pass while an implementation still loses the small gradient on the correct label? Give a numerical check in Python.

### Hard · Investigate the model’s assumptions

**8. A heavier penalty for missed spam.** A developer proposes multiplying the loss of every positive training row by a weight $\alpha>0$, leaving every negative row unchanged. Let $q$ be the true spam fraction in a group, with $0<q<1$. The expected weighted loss for a proposed output $p$ is

$$
R(p)=-\alpha q\ln p-(1-q)\ln(1-p).
$$

Find its minimizing $p$ and express its odds in terms of the original odds. Solve for $q$ given the weighted optimum. For $\alpha=4$ and $q=0.2$, compute the output and explain what thresholding it at 0.5 means. Does that implement the four-to-one costs of the email filter in Section 5.13?

**9. A pattern the two features cannot express.** In the order $(x,u)=(0,0),(1,0),(0,1),(1,1)$, four groups have spam fractions $[0.2,0.5,0.5,0.9]$. Each group has ten messages. Determine whether one score $b+wx+vu$ can attain all four preferred logits. If we fit the first three exactly, what probability follows for the fourth? Now add the product $xu$ as a feature with weight $r$. Find parameters matching all four groups. Explain why the first-three fit need not minimize total BCE for the original model.

**10. Why the three-weight answer is unique.** Return to the 28 training messages in Example 4. Start at their optimal parameters and choose a nonzero direction $\mathbf h=(h_b,h_w,h_v)^{\mathsf T}$. Move a distance controlled by the real number $t$ along this direction. For row $i$, write its new score as

$$
z_i(t)=z_i(0)+t s_i,\qquad s_i=h_b+h_wx_i+h_vu_i.
$$

Let $F(t)$ be the mean BCE of the resulting scores. Derive $F'(t)$ and $F''(t)$. Show that the second derivative is positive for every finite $t$ and that $F'(0)=0$. Conclude that no other parameter vector can achieve the same minimum. Finally, duplicate the feature $x$ in another column with its own weight. What happens to uniqueness?

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**Inputs and outputs.** A binary label $y$ is 0 or 1. Our spam filter uses two features $x,u$ and three adjustable numbers $b,w,v$. The logit $z$ is unrestricted. Its sigmoid is the estimated probability of class 1. The estimated probability of class 0 is $1-p$.

$$
z=b+wx+vu,\qquad p=\sigma(z)=\frac1{1+e^{-z}},
\qquad z=\ln\frac{p}{1-p}.
$$

Adding a weight $w$ to a score multiplies the odds by $e^w$. The sigmoid is steepest at zero, where its derivative $p(1-p)$ is $1/4$.

**Score the true outcome.** For hard labels the penalty is the negative natural log of the probability assigned to the observed class.

$$
\begin{aligned}
\ell(p,y)&=-y\ln p-(1-y)\ln(1-p),\\
B(z,y)&=\max(0,z)-yz+\ln(1+e^{-|z|}),\\
\frac{\partial B}{\partial z}&=p-y.
\end{aligned}
$$

Use the stable score formula or a logits-based library loss. For opposite labels at score zero both losses are $\ln2$. The derivatives have opposite signs.

**Train.** For $n$ rows, let $d_i=p_i-y_i$. The derivatives of mean BCE with respect to $b,w,v$ are

$$
\frac1n\sum_i d_i,\qquad
\frac1n\sum_i x_i d_i,\qquad
\frac1n\sum_i u_i d_i.
$$

Subtract the learning rate times each derivative. For a group of $m$ identical inputs with $s$ spam, the best free probability is $s/m$. If both classes occur, its logit is $\ln[s/(m-s)]$. Perfectly separated labels can drive weights upward in magnitude without a finite optimum.

**Decide.** When the probabilities represent the risks and correct decisions have zero cost, quarantine at $p\geq C_{\rm FP}/(C_{\rm FP}+C_{\rm FN})$. Use a separate validation set for model and threshold choices. Report both probability quality and action costs on untouched test data.

> **Appointment check.** At $z=\ln3$ the model gives spam probability 0.75. A legitimate label costs $\ln4$ nats and produces score derivative $+0.75$. If a false quarantine costs four times a missed spam, the cutoff is 0.8. Delivering the email is the lower-cost action.

<!-- page -->

### Mini project · Would you switch on this filter?

**Time budget** · About 40 minutes using the Section 7 notebook. All data are invented. Each row of the grouped table describes separate messages with the same pair of features. No message occurs in more than one split.

A small office currently delivers every message to the inbox. It wants to know whether your two-feature model justifies automatically moving some mail to a review folder. The office values a legitimate email sent to that folder as a mistake costing four units. A spam email left in the inbox costs one. Both correct decisions cost zero.

Here $x=1$ means that “offer” appears in the subject, and $u=1$ means the sender is missing from the address book. Each count pair shows **messages, then spam**. The final column gives message counts only.

| Group | $x$ | $u$ | Training | Validation | Test size |
|:--|--:|--:|:--|:--|--:|
| A | 0 | 0 | 10, 1 | 5, 1 | 5 |
| B | 1 | 0 | 4, 1 | 4, 1 | 5 |
| C | 0 | 1 | 4, 3 | 5, 3 | 5 |
| D | 1 | 1 | 10, 9 | 6, 6 | 5 |

### Agree on the rules before looking at test labels

1. Compare a **baseline**, a simple reference prediction, with the two-feature model. The baseline uses only an intercept. Fit both on the training messages. Choose the lower mean validation BCE. On an exact tie keep the baseline.
2. For the chosen model consider probability thresholds 0.50, 0.80 and 0.95. Quarantine on equality. Choose the lowest total validation cost. Break an exact cost tie by taking the higher threshold, which can quarantine fewer messages.
3. Freeze the coefficients and cutoff. Record the four group probabilities and how many messages will be quarantined in each test group. Keep these predictions unchanged when scoring.
4. Reveal the test labels. Report mean BCE, the four confusion counts, accuracy, total cost and cost per message. Compare with the office’s current action of delivering everything. End with a recommendation.

**What to hand in.** Turn in the two model scores, the validation decision table, a frozen prediction list, the final comparison and a short note to the office. Explain one reason a probability model might improve log loss without saving any decision cost.

Pause here to attempt the project. The worked solution begins on the next page. Test labels appear only after the choices are frozen.

<!-- page -->

### Mini project · Select the probability model

Run the code below after Section 7. The baseline sees only the column of ones. It has one freely adjustable score for all 28 training messages. With 14 spam, its best probability is $14/28=0.5$. Its logit is $\ln(14/14)=0$. It incurs $\ln2$ on every validation message regardless of label.

For the larger model, use the fitted coefficients from Section 7.5. The four probabilities are 0.10, 0.25, 0.75 and 0.90. Compute the validation sum for each group using its actual message count and labels.

| Group | Spam | Legitimate | Total validation loss | Approx. |
|:--|--:|--:|:--|--:|
| A | 1 | 4 | $-\ln0.10-4\ln0.90$ | 2.724027 |
| B | 1 | 3 | $-\ln0.25-3\ln0.75$ | 2.249341 |
| C | 3 | 2 | $-3\ln0.75-2\ln0.25$ | 3.635635 |
| D | 6 | 0 | $-6\ln0.90$ | 0.632163 |

Add the group totals and divide by the number of validation messages.

$$
L_{\rm val}\approx\frac{2.724027+2.249341+3.635635+0.632163}{20}
\approx0.462058.
$$

```python
V, vy = messages([5, 4, 5, 6], [1, 1, 3, 6])
base_b = fit_np(A[:, :1], y)[-1, 0]
base = np.array([base_b, 0., 0.])
models = [base, path[-1].copy()]
val_losses = [binary_rows(V @ p, vy)[0].mean() for p in models]
chosen_index = int(np.argmin(val_losses))
chosen = models[chosen_index].copy()
np.testing.assert_allclose(val_losses, [np.log(2), 0.4620582884])
print(np.round(val_losses, 6).tolist(), chosen_index)
```

Expected output

```text
[0.693147, 0.462058] 1
```

The two zero weights in `base` let us use the same three-column matrix for both models. `np.argmin` returns the first index attaining the minimum, so the baseline would win a tie. The two-feature model wins here. Its validation gain is approximately $0.693147-0.462058=0.231089$ nats per message.

<!-- page -->

### Mini project · Choose the action rule

The four validation groups contain $1+1+3+6=11$ spam emails and $4+3+2+0=9$ legitimate ones. Group decisions follow directly from the four probabilities.

- **At 0.50**, quarantine C and D. This catches $3+6=9$ spam and diverts two legitimate messages. A and B leave two spam in the inbox. The cost is $4(2)+2=10$.
- **At 0.80**, quarantine only D. It has six spam and no legitimate messages. The five spam in A, B and C remain in the inbox. The cost is $4(0)+5=5$.
- **At 0.95**, deliver all messages. All 11 spam reach the inbox. The cost is $4(0)+11=11$.

| Cutoff | TP | FP | TN | FN | Accuracy | Cost |
|--:|--:|--:|--:|--:|--:|--:|
| 0.50 | 9 | 2 | 7 | 2 | $16/20=80\%$ | 10 |
| 0.80 | 6 | 0 | 9 | 5 | $15/20=75\%$ | **5** |
| 0.95 | 0 | 0 | 9 | 11 | $9/20=45\%$ | 11 |

```python
def decision_report(y, decisions):
    truth = np.asarray(y)
    action = np.asarray(decisions)
    if truth.ndim != 1 or truth.shape != action.shape or not truth.size:
        raise ValueError("Need one decision per label")
    for values in (truth, action):
        if not np.isin(values, [0, 1]).all():
            raise ValueError("Labels and actions must be binary")
    tp = int(((action == 1) & (truth == 1)).sum())
    fp = int(((action == 1) & (truth == 0)).sum())
    tn = int(((action == 0) & (truth == 0)).sum())
    fn = int(((action == 0) & (truth == 1)).sum())
    accuracy = (tp + tn) / truth.size
    return tp, fp, tn, fn, accuracy, 4*fp + fn
```

The operator `&` requires both row conditions to hold. Adding the resulting true values counts matching rows. For example, a false positive satisfies both `action == 1` and `truth == 0`.

The highest accuracy occurs at 0.50, but the lowest cost occurs at 0.80. Raising the cutoff saves two false quarantines at four units apiece and lets three more spam messages through. The net saving is $2(4)-3=5$ units.

<!-- page -->

### Mini project · Freeze the choices

Use the validation decisions to make the selection. Python compares the entries of a tuple from left to right. Minimizing `(cost, -threshold)` first selects the lowest cost and then the largest threshold in a tie.

```python
reports = {}
for threshold in [0.50, 0.80, 0.95]:
    _, _, decisions = classify(V, chosen, threshold)
    reports[threshold] = decision_report(vy, decisions)
    print(threshold, reports[threshold])

cutoff = min(reports, key=lambda t: (reports[t][-1], -t))
frozen = chosen.copy()
test_counts = [5, 5, 5, 5]
T = np.repeat(four, test_counts, axis=0)
locked_z, locked_p, locked_actions = classify(T, frozen, cutoff)
assert cutoff == 0.80
print(locked_actions.reshape(4, 5).sum(axis=1).tolist())
```

Expected output

```text
0.5 (9, 2, 7, 2, 0.8, 10)
0.8 (6, 0, 9, 5, 0.75, 5)
0.95 (0, 0, 9, 11, 0.45, 11)
[0, 0, 0, 5]
```

`reshape(4, 5)` arranges the 20 decisions as four rows of five. This works here because we constructed the test matrix in group order with exactly five messages per group. Summing across each row counts the quarantines.

| Group | Score | Probability | Quarantined out of five |
|:--|:--|--:|--:|
| A | $-2\ln3$ | 0.10 | 0 |
| B | $-\ln3$ | 0.25 | 0 |
| C | $\ln3$ | 0.75 | 0 |
| D | $2\ln3$ | 0.90 | 5 |

At the exact fitted probabilities, **any** threshold strictly above 0.75 and at most 0.90 gives these same decisions. The validation exercise identified the best of three candidates. It could not distinguish 0.80 from, say, 0.85. Our cost calculation gave an independent reason to consider 0.80.

The test scores, probabilities and actions are now fixed. We have used only the sizes and feature patterns of the test groups. The next page supplies the labels.

<!-- page -->

### Mini project · Score the unopened test set

The reviewer found 0, 2, 4 and 4 spam messages in groups A through D. The predicted probabilities remain 0.10, 0.25, 0.75 and 0.90.

| Group | Spam | Legitimate | Action | Result |
|:--|--:|--:|:--|:--|
| A | 0 | 5 | Deliver | 5 TN |
| B | 2 | 3 | Deliver | 2 FN, 3 TN |
| C | 4 | 1 | Deliver | 4 FN, 1 TN |
| D | 4 | 1 | Quarantine | 4 TP, 1 FP |

Thus $\mathrm{TP}=4$, $\mathrm{FP}=1$, $\mathrm{TN}=5+3+1=9$ and $\mathrm{FN}=2+4=6$. Accuracy is $(4+9)/20=0.65$. The total cost is $4(1)+6=10$ units, or $10/20=0.5$ per message.

The four test loss sums are $-5\ln0.9$, $-2\ln0.25-3\ln0.75$, $-4\ln0.75-\ln0.25$ and $-4\ln0.90-\ln0.10$. Hence

$$
L_{\rm test}\approx
\frac{0.526803+3.635635+2.537023+2.724027}{20}
\approx0.471174.
$$

```python
test_A, test_y = messages(test_counts, [0, 2, 4, 4])
np.testing.assert_array_equal(test_A, T)
test_bce = binary_rows(locked_z, test_y)[0].mean()
test_report = decision_report(test_y, locked_actions)
deliver_all = decision_report(test_y, np.zeros_like(test_y))
assert test_report == (4, 1, 9, 6, 0.65, 10)
assert deliver_all[-1] == 10
np.testing.assert_allclose(test_bce, 0.4711743662)
print(round(float(test_bce), 6), test_report)
```

Expected output

```text
0.471174 (4, 1, 9, 6, 0.65, 10)
```

**A useful audit.** The predicted number of spam emails is $5(0.10+0.25+0.75+0.90)=10$. There were indeed ten spam emails. Yet the four group frequencies were $0,0.4,0.8,0.8$. Matching the total does not establish calibration within groups, especially with only five test emails per group.

<!-- page -->

### Mini project · Explain the result to the office

The office needs to decide whether the filter should change the routing of real messages. Separate two comparisons.

**Probability quality.** The intercept-only baseline assigns 0.5 to every message. Its test BCE is $\ln2\approx0.693147$. The fitted model achieves about 0.471174. The improvement in mean log loss is $0.693147-0.471174=0.221973$ nats per message. We can reproduce the score independently with the PyTorch coefficients and the frozen test features.

```python
with torch.no_grad():
    test_features = torch.tensor(T, dtype=dtype)
    test_target = torch.tensor(test_y, dtype=dtype)
    selected = [base, torch_path[-1]][chosen_index]
    learned = torch.tensor(selected, dtype=dtype)
    torch_z = test_features @ learned
    torch_loss = F.binary_cross_entropy_with_logits(
        torch_z, test_target)
    torch_actions = torch.sigmoid(torch_z) >= cutoff
np.testing.assert_allclose(torch_z.numpy(), locked_z, atol=1e-12)
np.testing.assert_allclose(torch_loss.item(), test_bce)
np.testing.assert_array_equal(torch_actions.numpy(), locked_actions)
```

**Decision cost.** Delivering everything misses all ten spam messages and never quarantines legitimate mail. Its cost is ten. The fitted filter catches four spam messages, saving four units. It also quarantines one legitimate message, costing four units. The net saving is zero.

| Test action rule | Correct decisions | Total cost | Cost per message |
|:--|--:|--:|--:|
| Deliver everything | 10 of 20 | 10 | 0.50 |
| Quarantine at 0.80 | 13 of 20 | 10 | 0.50 |

The baseline forecast and the current action rule are different objects. An office can deliver everything without making any numerical probability forecast. We compared the fitted probabilities with a constant forecast and the selected actions with the existing policy.

> **Sample recommendation.** Keep delivering messages while the filter runs in the background and records its proposed decisions. It caught four spam messages in our 20-message test, but delaying one legitimate email canceled the saving. Review more messages, especially those the filter would quarantine. Record both kinds of mistake and check whether four units still represents the impact of a delayed legitimate message. The current test gives no evidence of a net saving on these 20 messages.

If the office revises the model or costs after reviewing these outcomes, evaluate the revised system on a fresh test set. Do not reuse the same 20 messages for a new claim of performance.

<!-- page -->

## Solutions to the ten exercises

### 1. One new feature

The original probability is $p=0.20=1/5$. Its complement is $1-1/5=4/5$. Hence the odds are $(1/5)/(4/5)=1/4$ and the logit is $\ln(1/4)=-\ln4\approx-1.386294$.

The new feature adds $\ln6$ to the logit. Use the product rule for logs, then exponentiate to get the new odds.

$$
\begin{aligned}
z_{\rm new}&=\ln(1/4)+\ln6=\ln(6/4)=\ln(3/2),\\
o_{\rm new}&=e^{\ln(3/2)}=3/2,\\
p_{\rm new}&=\frac{3/2}{1+3/2}
=\frac{3/2}{5/2}=\frac35=0.60.
\end{aligned}
$$

The rise is $0.60-0.20=0.40$, or 40 percentage points. At threshold 0.5 we first deliver and then quarantine. At threshold 0.8 we deliver in both cases. The odds multiplied by six. The probability multiplied by $0.60/0.20=3$.

### 2. The two losses of one logit

The logit $-\ln4$ corresponds to odds $e^{-\ln4}=1/4$. Divide those odds by one plus the odds to get $p=(1/4)/(5/4)=1/5=0.2$. The probability of legitimate mail is $1-0.2=0.8$.

| Label | Probability on truth | Loss | Derivative $p-y$ |
|:--|--:|:--|--:|
| 0 | 0.8 | $-\ln(4/5)=\ln(5/4)\approx0.223144$ | $0.2$ |
| 1 | 0.2 | $-\ln(1/5)=\ln5\approx1.609438$ | $-0.8$ |

Subtract in the requested order.

$$
B(z,0)-B(z,1)=\ln(5/4)-\ln5
=\ln\left(\frac{5/4}{5}\right)=\ln(1/4)=-\ln4.
$$

For a spam label the derivative is $-0.8$. If the score itself is adjustable, a step of size $\eta>0$ gives $z_{\rm new}=z-\eta(-0.8)=z+0.8\eta$. The sigmoid is increasing, so the spam probability rises. The model initially assigned just one fifth of its probability to the outcome that occurred.

<!-- page -->

### 3. Three messages

The first and third messages are spam, so take their predicted probabilities directly. The middle message is legitimate, so use its complement. This gives $0.8,1-0.4=0.6,0.2$.

$$
\begin{aligned}
L&=\frac{-\ln0.8-\ln0.6-\ln0.2}{3}\\
&=\frac{-\ln(0.8\times0.6\times0.2)}{3}\\
&=\frac{-\ln(0.096)}{3}\approx0.781136.
\end{aligned}
$$

At threshold 0.5 only message 1 is quarantined. The actions are $[1,0,0]$. There is one true positive, one true negative and one false negative. Accuracy is $2/3$ and total cost is $4(0)+1=1$.

At threshold 0.3 the actions are $[1,1,0]$. Message 2 becomes a false positive while message 3 remains a false negative. Accuracy drops to $1/3$ and cost becomes $4(1)+1=5$. The probabilities and observed labels stayed fixed, so BCE remains 0.781136 at both thresholds.

### 4. Take one step

At $b=w=0$ every score is zero and every probability is 0.5. Both labels cost $-\ln0.5=\ln2$, so the mean is $\ln2\approx0.693147$.

| $x_i$ | $y_i$ | $d_i=0.5-y_i$ | $x_i d_i$ |
|--:|--:|--:|--:|
| $-1$ | 0 | 0.5 | $-0.5$ |
| 0 | 0 | 0.5 | 0 |
| 1 | 1 | $-0.5$ | $-0.5$ |

The derivatives are $g_b=(0.5+0.5-0.5)/3=1/6$ and $g_w=(-0.5+0-0.5)/3=-1/3$. Subtract the same rate times each.

$$
b_1=0-0.6(1/6)=-0.1,\qquad
w_1=0-0.6(-1/3)=0.2.
$$

The updated logits are $-0.1-0.2=-0.3$, $-0.1+0=-0.1$ and $-0.1+0.2=0.1$. For labels 0, 0 and 1 the softplus arguments are $-0.3,-0.1,-0.1$.

$$
L_1=\frac{\ln(1+e^{-0.3})+2\ln(1+e^{-0.1})}{3}
\approx\frac{0.554355+2(0.644397)}{3}\approx0.614383.
$$

Comparing the logits with zero gives $[0,0,1]$. Accuracy is $3/3=1$. The probabilities still lie close to one half. These three points are completely separated after just one step.

<!-- page -->

### 5. Two mailboxes, one model

Quarantining costs $(1-p)C_{\rm FP}$ in expectation. Delivering costs $pC_{\rm FN}$. Setting these equal at the decision boundary gives

$$
\begin{aligned}
(1-\tau)C_{\rm FP}&=\tau C_{\rm FN},\\
C_{\rm FP}&=\tau(C_{\rm FP}+C_{\rm FN}),\\
\tau&=\frac{C_{\rm FP}}{C_{\rm FP}+C_{\rm FN}}.
\end{aligned}
$$

Subtract this fraction from one to obtain $1-\tau=C_{\rm FN}/(C_{\rm FP}+C_{\rm FN})$. Dividing the two fractions cancels their denominators. Thus the logit boundary is $\ln[\tau/(1-\tau)]=\ln(C_{\rm FP}/C_{\rm FN})$.

**Office 1.** Use $C_{\rm FP}=9$ and $C_{\rm FN}=1$. The probability cutoff is $9/(9+1)=0.9$. The logit cutoff is $\ln9\approx2.197225$. At $p=0.85$ the expected cost of delivery is $0.85(1)=0.85$. Quarantine costs $0.15(9)=1.35$. Deliver.

**Office 2.** Use $C_{\rm FP}=2$ and $C_{\rm FN}=3$. The probability cutoff is $2/(2+3)=0.4$. The logit cutoff is $\ln(2/3)\approx-0.405465$. At $p=0.85$ delivery costs $0.85(3)=2.55$. Quarantine costs $0.15(2)=0.30$. Quarantine.

### 6. A constant probability

Two spam messages and six legitimate ones give the shared score derivative

$$
\frac{2(p-1)+6p}{8}=\frac{8p-2}{8}=p-\frac14.
$$

This derivative vanishes at $p=1/4$. It is negative below that value and positive above, so $1/4$ minimizes the loss. Its logit is $\ln[(1/4)/(3/4)]=\ln(1/3)\approx-1.098612$.

$$
\begin{aligned}
L_*&=-\frac{2\ln(1/4)+6\ln(3/4)}{8}\\
&\approx\frac{2(1.386294)+6(0.287682)}8\approx0.562335.
\end{aligned}
$$

At $z=0$, $p=0.5$, the mean loss is $\ln2\approx0.693147$ and the derivative is $0.5-0.25=0.25$. The loss falls by about $0.693147-0.562335=0.130812$ nats per message at the optimum. Identical features force identical predictions. At threshold 0.5 the optimal probability gives six correct decisions and misses both spam messages.

<!-- page -->

### 7. An extreme score

With $z=80$ and $y=0$, the stable loss is

$$
\begin{aligned}
B(80,0)&=\ln(1+e^{80})\\
&=\ln[e^{80}(1+e^{-80})]\\
&=80+\ln(1+e^{-80}).
\end{aligned}
$$

Here $e^{-80}\approx1.8048514\times10^{-35}$. The added term is too small to change 80 in ordinary 64-bit arithmetic. The derivative is $p=1/(1+e^{-80})$, which rounds to $1.0000$ at four decimal places.

For $y=1$, the exact loss is $B(80,1)=\ln(1+e^{-80})$. To see why this is close to $e^{-80}$, let $t=e^{-80}$. The slope of $\ln(1+t)$ at zero is $1/(1+0)=1$ and its value at zero is 0. Thus for very small $t$, $\ln(1+t)$ is approximately $t$. The derivative of the loss with respect to the score is

$$
\begin{aligned}
p-1&=\frac{1}{1+e^{-80}}-1\\
&=\frac{1-(1+e^{-80})}{1+e^{-80}}\\
&=-\frac{e^{-80}}{1+e^{-80}}=-\sigma(-80).
\end{aligned}
$$

Its magnitude rounds to zero at four decimals. Keeping scientific notation reveals the negative derivative of approximately $-1.80485\times10^{-35}$. A program using a rounded $p=1$ gives the correct-looking derivative 1 for label 0 but exactly zero for label 1.

**Code check.** Run after Section 7. We test the sign separately because an ordinary absolute tolerance could treat zero as close enough to such a tiny derivative.

```python
cost80, grad80 = binary_rows([80., 80.], [0., 1.])
assert cost80[0] == 80 and grad80[0] == 1
assert cost80[1] > 0 and grad80[1] < 0
np.testing.assert_allclose(grad80[1], -np.exp(-80),
                           rtol=1e-12, atol=0)
print(f"{cost80[1]:.6e}", f"{grad80[1]:.6e}")
```

Expected output

```text
1.804851e-35 -1.804851e-35
```

A vanishingly small correction on a very confident correct prediction is expected. The large, finite correction for the confidently wrong label matters much more for training.

<!-- page -->

### 8. A heavier penalty for missed spam

Hold $q$ and $\alpha$ fixed. Differentiate each part of the proposed objective.

$$
\begin{aligned}
R'(p)
&=-\frac{\alpha q}{p}+\frac{1-q}{1-p}\\
&=\frac{-\alpha q(1-p)+(1-q)p}{p(1-p)}\\
&=\frac{-\alpha q+\alpha qp+p-pq}{p(1-p)}\\
&=\frac{p(\alpha q+1-q)-\alpha q}{p(1-p)}.
\end{aligned}
$$

The denominator is positive throughout $(0,1)$. The numerator increases with $p$ because $\alpha q+1-q>0$. Its only zero is therefore a minimum.

$$
p_*(\alpha q+1-q)=\alpha q,\qquad
p_*=\frac{\alpha q}{\alpha q+1-q}.
$$

Subtract from one to get $1-p_*=(1-q)/(\alpha q+1-q)$. Divide the two expressions to obtain

$$
\frac{p_*}{1-p_*}=\alpha\frac{q}{1-q}.
$$

The optimal odds are multiplied by $\alpha$. Taking logarithms shows that the logit shifts by $\ln\alpha$. To recover the unweighted probability at this ideal optimum, rearrange the odds equation.

$$
\begin{aligned}
p_*(1-q)&=\alpha q(1-p_*),\\
p_*-p_*q&=\alpha q-\alpha qp_*,\\
p_*&=q[\alpha(1-p_*)+p_*],\\
q&=\frac{p_*}{\alpha(1-p_*)+p_*}.
\end{aligned}
$$

For $\alpha=4$ and $q=0.2$, the optimum is $4(0.2)/[4(0.2)+0.8]=0.8/1.6=0.5$. Thresholding the weighted output at 0.5 means requiring weighted odds at least one. Thus $\alpha q/(1-q)\geq1$, or $\alpha q\geq1-q$, which gives $q\geq1/(1+\alpha)=0.2$.

The office wanted a cutoff of 0.8 on the true probability. It charged more for a false quarantine. Increasing the positive training weight encourages **more** quarantines. For the ideal equation to match 0.8 at a weighted cutoff of 0.5, we would need $1/(1+\alpha)=0.8$, giving $\alpha=0.25$. The ordinary probability model with an explicit action cutoff keeps that distinction visible. A restricted model or imperfect fit may depart from the ideal weighted solution.

<!-- page -->

### 9. A pattern the two features cannot express

Convert each observed fraction $q$ to the score $\ln[q/(1-q)]$ that minimizes its own group loss. The group order is important.

| $(x,u)$ | $q$ | Odds | Desired score |
|:--|--:|--:|:--|
| $(0,0)$ | 0.2 | $1/4$ | $-\ln4$ |
| $(1,0)$ | 0.5 | 1 | 0 |
| $(0,1)$ | 0.5 | 1 | 0 |
| $(1,1)$ | 0.9 | 9 | $\ln9$ |

At $(0,0)$ the intercept alone sets the score, so $b=-\ln4$. To match the next two groups, solve

$$
\begin{aligned}
b+w&=0,& w&=-b=\ln4,\\
b+v&=0,& v&=-b=\ln4.
\end{aligned}
$$

These three equations exhaust the adjustable numbers in the proposed rule. At $(1,1)$ they give $b+w+v=-\ln4+\ln4+\ln4=\ln4$. Converting back gives $4/(1+4)=0.8$. The target was 0.9. There is no parameter setting in this three-number model that matches all four fractions.

### Why fitting the first three exactly is suboptimal here

The first three groups are at their preferred probabilities, so their summed derivatives $mp-s$ vanish. In the fourth group the sum is $10(0.8)-9=-1$. Every row there has inputs $[1,1,1]$. Its contribution to the gradient of the overall mean is

$$
\frac{-1}{40}(1,1,1)=(-0.025,-0.025,-0.025).
$$

Even moving just the intercept upward by a sufficiently small amount reduces the total loss because the derivative in that direction is negative. The optimum of the original model must compromise across groups.

### Add the product feature

An **interaction** lets the effect of one feature depend on another. Here the product $xu$ is zero on the first three groups and one on the fourth. Retain the first three parameters and add $r xu$ to the score. At $(1,1)$ the new requirement is

$$
\ln4+r=\ln9,\qquad r=\ln9-\ln4=\ln(9/4).
$$

The fourth group’s odds go from 4 to $4(9/4)=9$. Its new probability is $9/(1+9)=0.9$. The earlier scores are unchanged, so all four groups now attain their individual minima.

<!-- page -->

### 10. Why the three-weight answer is unique

A direction $\mathbf h$ specifies how to change all three parameters together. At position $t$, the parameters are $b_*+t h_b$, $w_*+t h_w$ and $v_*+t h_v$. The stars denote the fitted values from Example 4. Substitute these into the score for message $i$.

$$
\begin{aligned}
z_i(t)
&=(b_*+t h_b)+(w_*+t h_w)x_i+(v_*+t h_v)u_i\\
&=b_*+w_*x_i+v_*u_i+t(h_b+h_wx_i+h_vu_i)\\
&=z_i(0)+t s_i.
\end{aligned}
$$

Write $p_i(t)=\sigma(z_i(t))$. The derivative of the score with respect to $t$ is $s_i$, a constant for each message. Use the chain rule on the mean of the 28 losses.

$$
\begin{aligned}
F(t)&=\frac1{28}\sum_i B(z_i(t),y_i),\\
F'(t)&=\frac1{28}\sum_i
\frac{\partial B}{\partial z_i}\frac{dz_i}{dt}\\
&=\frac1{28}\sum_i[p_i(t)-y_i]s_i.
\end{aligned}
$$

For the second derivative, $y_i$ and $s_i$ stay fixed. Only $p_i(t)$ changes. Apply the chain rule to the sigmoid.

$$
\begin{aligned}
\frac{dp_i}{dt}&=p_i(t)[1-p_i(t)]s_i,\\
F''(t)&=\frac1{28}\sum_i\frac{dp_i}{dt}s_i\\
&=\frac1{28}\sum_i p_i(t)[1-p_i(t)]s_i^2.
\end{aligned}
$$

For finite $t$, every probability is strictly between zero and one, so the factor on each square is positive. All terms are nonnegative. For the sum to be zero, every $s_i$ would have to vanish. Looking at only three groups already rules this out.

- Group A, with features $(0,0)$, would require $h_b=0$.
- Group B, with features $(1,0)$, would require $h_b+h_w=0$, hence $h_w=0$.
- Group C, with features $(0,1)$, would require $h_b+h_v=0$, hence $h_v=0$.

This would be the zero direction, contrary to our choice. Therefore $F''(t)>0$ for every finite $t$ along every nonzero direction.

<!-- page -->

### 10 continued · From a positive second derivative to a unique fit

At $t=0$, all rows in each group have the same fitted probability and the same value of $s_i$. Within a group of $m$ rows and $s$ spam examples, the fitted probability is $s/m$. Sum its probability errors.

$$
\sum_{i\ \text{in group}}[p_i(0)-y_i]
=m\left(\frac{s}{m}\right)-s=0.
$$

Multiplying this sum by the group’s common directional score change leaves zero. Adding the four group contributions and dividing by 28 gives $F'(0)=0$.

Since $F''(t)>0$, the first derivative increases strictly with $t$. For $t>0$ it is greater than $F'(0)=0$, so $F$ increases as we move right from zero. For $t<0$ the first derivative is negative, so $F$ decreases as we approach zero from the left. Every nonzero $t$ therefore gives $F(t)>F(0)$.

Take any other parameter vector. Choose $\mathbf h$ to be that vector minus the fitted vector. It is nonzero, and $t=1$ lands exactly on the proposed alternative. Since $F(1)>F(0)$, this alternative cannot tie the fitted model. The proof applies to every other vector.

### Duplicate a column

Give the extra copy of $x$ a weight $r$. The new score is

$$
z=b+wx+vu+rx=b+(w+r)x+vu.
$$

Only the sum $w+r$ affects the prediction. Starting with the old fit and $r=0$, pick any real $a$ and replace $w$ by $w+a$ and $r$ by $-a$. Their new sum is $w+a-a=w$. Every score, probability and loss stays the same.

In the new parameter order $(b,w,v,r)$ consider the direction $(0,1,0,-1)$. It is nonzero, but the score changes on every row by $0+1x+0u-1x=0$ per unit step. Its second derivative of the loss along the direction is zero. The original proof fails at exactly the point where it relied on the features forcing every component of the direction to vanish.

The fitted scores on our four groups remain determined, while the weights of the two copies can trade places continuously. Predicting well and identifying a unique set of coefficients are distinct questions.

> **Bridge to Chapter 8.** A single logit was enough because the second probability followed from the first by subtraction. If an inbox must place each message in exactly one of three folders, knowing one probability leaves two others to determine. The next chapter shows how to turn a set of scores into probabilities that sum to one and how to score the observed class.
