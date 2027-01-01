# Chapter 9 · Maximum Likelihood

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 2 · Losses**

## 1. Why it matters in AI

The support desk from Chapter 8 wants two predictions for each incoming message. Which team should answer it? When will the first reply arrive?

For the team, we trained a classifier by penalizing a small probability on the correct answer. For the reply time, we could train a line by squaring the error in minutes. Those rules look unrelated. What would justify choosing one of them on a new problem, such as predicting how many messages will arrive next hour?

A **probability model** describes the outcomes that might occur and how likely they are. Its **parameters** are numbers we can change to produce different forecasts. Once the observations are recorded, hold them still. Now vary the parameters and ask which setting gives those observations the greatest support under the model. The function used for that comparison is the **likelihood**. Choosing a setting where it is largest is **maximum likelihood estimation**.

This changes how we design a **loss**, a number we try to reduce during training. We first describe what a plausible outcome looks like. That choice will tell us what kinds of errors the loss should penalize and by how much.

### A real example from language modeling

A **language model** assigns probabilities to text. One way to do this is to predict each next word given the words already seen. In [PyTorch’s word language model](https://github.com/pytorch/examples/blob/main/word_language_model/main.py), the training code moves the text forward by one position to get the correct next words. The [model code](https://github.com/pytorch/examples/blob/main/word_language_model/model.py) returns the logarithms of the predicted probabilities. A function named `NLLLoss` takes the entry for each observed word, reverses its sign and averages the results.

We will derive why that trains a model to give greater probability to the observed text. The words can depend on one another. We will also see why that dependence matters when we multiply probabilities.

> **The desk’s puzzle.** Two systems forecast exactly the same reply times. Every squared error is identical, yet one system gives better probability forecasts. What extra number can a system learn, and how can we check whether it helps?

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 Outcomes, events and conditional probability

An **outcome** is one possible result. An **event** is a collection of outcomes. A **random variable** assigns a value to the result of an uncertain process. We use a capital letter such as $Y$ before we observe the value and a lowercase letter $y$ for the value that occurred. A **label** is an observed answer used for training or evaluation.

Suppose a message is **escalated** when the first team asks a specialist for help. Set $Y=1$ for escalation and $Y=0$ otherwise. If the chance of escalation is $p$, then

$$
\Pr(Y=1)=p,\qquad \Pr(Y=0)=1-p.
$$

Here $\Pr$ means probability. The two events exclude each other and together cover all cases. A variable taking just 0 and 1 is called a **Bernoulli variable**.

A **conditional probability** restricts attention to cases where specified information holds. For events $A,B$ with $\Pr(A)>0$, the probability of $B$ given $A$ is the share of $A$ in which $B$ also occurs. The intersection $A\cap B$ means both occur.

$$
\Pr(B\mid A)=\frac{\Pr(A\cap B)}{\Pr(A)},\qquad
\Pr(A\cap B)=\Pr(A)\Pr(B\mid A).
$$

Take 100 equally likely records. Suppose 40 are from busy periods and 12 of those were escalated. Let $A$ mean busy and $B$ mean escalated. Then

$$
\Pr(A)=\frac{40}{100},\quad
\Pr(B\mid A)=\frac{12}{40},\quad
\Pr(A\cap B)=\frac{40}{100}\frac{12}{40}=\frac{12}{100}.
$$

Two events are **independent** if the probability of both equals the product of their probabilities. When $\Pr(A)>0$, this is equivalent to $\Pr(B\mid A)=\Pr(B)$. We cannot infer independence from the table above because we have yet to learn how many quiet-period messages were escalated.

When we know an input such as the queue size, we can model the label **given** that information. A measured input available at prediction time is a **feature**. The same label can have different chances at different feature values.

<!-- page -->

### 2.2 Mass, density and the units of a measurement

A **discrete** variable has separate possible values we can list, such as the number of calls. A **probability mass function** assigns a probability to each value. These masses add to one.

For a **continuous** measurement we allow values throughout an interval. A **probability density** $f(t)$ describes how probability is distributed there. It is nonnegative and has total area one. The integral sign means to add up thin strips of area. Between endpoints $a$ and $b$ with $a<b$,

$$
\Pr(a\le Y\le b)=\int_a^b f(t)\,dt.
$$

Here $t$ runs across the interval and $dt$ indicates the variable of integration. Near a point $t$ where the density is continuous, a narrow strip of width $h$ has area approximately $h f(t)$. A single point has width zero and probability zero.

Suppose the time of a scheduled check is uniformly distributed over a half-minute window. **Uniform** means the density is constant throughout that window. To make the total area one, the height must satisfy

$$
\text{height}\times0.5=1,\qquad \text{height}=2\text{ per minute}.
$$

Inside the window a tenth of a minute has probability $2(0.1)=0.2$. Measuring the same interval as 6 seconds in a 30-second window gives $(1/30)(6)=0.2$. The height changed with the units. The event probability stayed the same. A density can exceed one.

### 2.3 Center, spread and a signed error

The **mean** $\mu$ of a distribution is its probability-weighted average. Write $\mathbb E$ for this averaging operation, called expectation. For a discrete variable with masses $p(y)$, $\mu=\mathbb E[Y]=\sum_y y p(y)$. For a density we use $\int t f(t)\,dt$ over all possible values.

A **residual** is the observation minus its prediction, $r=y-\mu$. The **variance** $v=\mathbb E[(Y-\mu)^2]$ is the mean squared distance from the distribution’s mean. The **standard deviation** $\sigma=\sqrt v$ measures spread in the original units. If $Y$ takes $-2$ and $2$ minutes with equal probability, then $\mu=0$, $v=(4+4)/2=4$ squared minutes and $\sigma=2$ minutes.

<!-- page -->

### 2.4 Sums, products and logs

Let $n$ be a positive integer and let $i$ label an observation from 1 to $n$. For numbers $a_1,\ldots,a_n$, a sum adds the terms and a product multiplies them.

$$
\sum_{i=1}^n a_i=a_1+\cdots+a_n,\qquad
\prod_{i=1}^n a_i=a_1\cdots a_n.
$$

The **natural logarithm** $\ln a$ is the exponent that produces $a>0$ from the base $e\approx2.71828$. The **exponential** $\exp(t)=e^t$ reverses the logarithm. Thus $\ln(e^t)=t$ and $e^{\ln a}=a$. For positive $a,b$, write $u=\ln a$ and $w=\ln b$. Then

$$
\begin{aligned}
\ln(ab)&=\ln(e^u e^w)=\ln(e^{u+w})=u+w=\ln a+\ln b,\\
\ln(a/b)&=\ln(e^{u-w})=u-w=\ln a-\ln b.
\end{aligned}
$$

Applying the product identity repeatedly gives

$$
\ln\left(\prod_{i=1}^n a_i\right)=\sum_{i=1}^n\ln a_i,
\qquad \ln(a^t)=t\ln a.
$$

For the power identity, substitute $a=e^u$. Then $\ln[(e^u)^t]=\ln(e^{ut})=ut$. In particular, $\ln\sqrt a=\tfrac12\ln a$. There is no parallel rule for adding inside a logarithm. For example $\ln(1+1)=\ln2$ while $\ln1+\ln1=0$.

### 2.5 How to compare two settings

The logarithm is strictly increasing, so if $0<a<b$ then $\ln a<\ln b$. Multiplying by $-1$ reverses that inequality. As a result the larger of two positive likelihoods has the smaller negative logarithm.

Take probabilities $1/4$ and $1/2$. Their negative logs are $\ln4\approx1.386$ and $\ln2\approx0.693$. Using natural logarithms gives the unit **nat**. An event of probability $1/e$ has negative log probability 1 nat. A probability of zero has no finite log. Its negative log penalty is taken to be $+\infty$, the limit as the probability approaches zero from above.

<!-- page -->

### 2.6 Finding a minimum or maximum

A **derivative** $g'(t)$ measures the local rate of change of a function $g$ as its input $t$ changes. A positive slope means the function is locally increasing. A negative slope means it is locally decreasing. We will use

$$
\frac{d}{dt}\ln t=\frac1t\quad(t>0),\qquad
\frac{d}{dt}e^t=e^t,\qquad
\frac{d}{dt}t^k=k t^{k-1}
$$

where the power and its derivative exist. Add derivatives term by term. The **chain rule** multiplies slopes along a sequence of changes. For $u=u(t)$ and a differentiable function $g$, $d[g(u)]/dt=g'(u)\,du/dt$. For example, with $u=y-t$ and $y$ fixed,

$$
\frac{d}{dt}(y-t)^2=2(y-t)(-1)=2(t-y).
$$

A zero derivative can mark a maximum, a minimum or neither. If the function increases all the way up to a point and decreases afterward, the point is a maximum. The reverse pattern gives a minimum. Always check allowed endpoints as well.

For a function of several parameters a **partial derivative** varies just one, holding the rest fixed. The **gradient** collects those derivatives. In **gradient descent** we subtract a small positive multiple of that gradient to reduce a loss. The multiplier is the **learning rate**.

### 2.7 A line written as a matrix product

Put the input values $x_i$ into a matrix $X$ with a column of ones followed by a column of inputs. With parameter vector $\beta$ containing an intercept $a$ and slope $w$, the predictions are $\mu=X\beta$. Row $i$ is the sum of the matching products, $1(a)+x_iw=a+w x_i$. For example,

$$
\begin{bmatrix}1&-1\\1&1\end{bmatrix}
\begin{bmatrix}1\\3\end{bmatrix}
=\begin{bmatrix}1-3\\1+3\end{bmatrix}
=\begin{bmatrix}-2\\4\end{bmatrix}.
$$

The **transpose** $X^\top$ exchanges rows and columns. Multiplying $X^\top$ by a vector of residuals $r$ gives one sum per feature. With this two-column design the sums are $\sum_i r_i$ and $\sum_i x_i r_i$. This will let us update both weights in one line of Python.

<!-- page -->

## 3. Intuition · Replaying the same shift

Imagine a simulator with a dial marked $p$. Each time a message arrives, the simulator turns on a red escalation light with probability $p$, independently of earlier messages. Set the dial to 0.5 and ask what the simulator might produce. This is a probability question with the setting held fixed.

Now imagine you come to work and find a recording of yesterday’s four lights. They went on, off, on, on. The dial setting is missing. Keep the recording in front of you and ask which setting would have made **this exact sequence** easiest to produce.

For any setting $p$ the four required outcomes have chances $p,1-p,p,p$. Multiplying gives the likelihood $L(p)=p(1-p)pp=p^3(1-p)$.

![Likelihood of the recorded flags 1, 0, 1, 1 as the escalation probability varies. The peak at three quarters is higher than the value at one half.](figures/ch09-likelihood.svg)

At $p=0$ the simulator cannot account for the three red lights. At $p=1$ it cannot account for the one dark light. The best setting lies in between. Even at its peak this particular sequence has probability only about 0.105. Many other sequences could occur.

> The horizontal axis is a list of possible dial settings. The vertical axis tells us how each one scores the same record. Reading across that curve does not tell us the probability that a particular setting was used.

<!-- page -->

### What would a recording of time look like?

Now the recorder measures a signed timing error, the number of minutes a reply arrives after its predicted time. An early reply has negative error. Picture a sheet of graph paper under a bell-shaped stencil. Its height gives a density. The area over a range of times gives the probability of landing in that range.

A **Gaussian** or **normal distribution** has a symmetric bell-shaped density. Here its center is zero and its standard deviation is one minute. A computer can approximate the shaded area by adding thin vertical strips.

![A normal density centered at zero with standard deviation one minute. The height at zero is about 0.399 per minute. The area between minus one and one minute is about 0.683.](figures/ch09-density.svg)

The curve’s height at the center is about 0.399 per minute. A narrow recording window from $-0.005$ to $0.005$ minutes has width $0.01$. Its probability is approximately $0.399\times0.01=0.00399$. The area from $-1$ to $1$ is much larger, about 0.683.

Imagine sliding the stencil left or right to put tall parts near many recorded points. You can also stretch it horizontally. Because the area must remain one, a wider curve becomes shorter. A very narrow curve puts a great deal of density near its center and almost none even a short distance away.

For comparable tiny windows, multiplying the heights tells us which setting scores the collection of points best. Changing the width of the model’s bell curve is part of the fit. Changing the width of the recorder’s measurement windows would change what was observed. We will keep those two widths separate.

<!-- page -->

## 4. Formal definitions

### 4.1 Specify the observation and what we condition on

Let $D$ be the recorded dataset of $n$ pairs $(x_i,y_i)$, with $i=1,\ldots,n$. Each $x_i$ contains features known before the prediction. Each $y_i$ is a recorded value of the corresponding random variable $Y_i$. We treat the inputs as given. This is **conditional modeling**. For example, we can predict reply time given the queue size without predicting how often that queue size occurs.

Write $\theta$ (theta) for all adjustable parameters together, and $\Theta$ for their allowed set, called the **parameter space**. A **model family** gives one distribution for each allowed setting. Use $f_\theta(y\mid x)$ for the conditional mass or density at outcome $y$. The subscript identifies the parameter setting.

| Observation | Example of $\theta$ | Meaning of $f_\theta$ |
|:--|:--|:--|
| Escalated or not | $p$ between 0 and 1 | Mass of the recorded flag |
| First team | A vector of class probabilities | Mass of the recorded team |
| Signed time in minutes | A mean and a positive variance | Density at the recorded time |
| New messages in an hour | An expected count | Mass of the recorded count |

The **joint distribution** describes the observations together. Write $y_{1:n}$ for the ordered list $y_1,\ldots,y_n$, and similarly $x_{1:n}$ for the features. The colon in the subscript indicates a range of positions. Define the **likelihood function** by evaluating the joint mass or density at the observed values.

$$
L(\theta)=f_\theta(y_{1:n}\mid x_{1:n}).
$$

On the right, the same letter $f$ now describes the whole collection. As a distribution over possible outcomes at a fixed $\theta$, masses sum to one or densities integrate to one. In $L(\theta)$ the data are fixed and the argument is $\theta$. There is no requirement that $L$ sum or integrate to one over $\Theta$.

**What it does not answer.** A probability statement about the parameter itself, given the data, would require extra assumptions about how we regard different settings before seeing any data. Maximizing $L$ alone supplies a fitted value. It does not attach a probability to that value.

<!-- page -->

### 4.2 The product assumption

The labels are **conditionally independent given the inputs** if their joint conditional distribution factors into a product of individual conditional distributions. In this chapter’s independent-row models we also assume that the features for row $i$ contain all the input information the model uses for that row. Then

$$
L(\theta)=\prod_{i=1}^n f_\theta(y_i\mid x_i).
$$

Rows need not have the same mean. For example, $\mu_i=a+w x_i$ allows a different predicted time for every queue size. All rows still use the same parameters $a,w$. When observations are both independent and drawn from the same distribution, they are called **independent and identically distributed**, often abbreviated **i.i.d.**

Consider two replies from the same incident. Knowing that the first needed escalation could change the probability that the second does too, even after we know the queue sizes. We would need to model that dependence or change the unit of observation. A duplicate copy of one record supplies no independent evidence at all.

### 4.3 Four related quantities

We use the following notation for a positive likelihood. The logarithm of zero is interpreted as $-\infty$ when comparing impossible outcomes.

| Symbol | Definition | Preferred direction |
|:--|:--|:--|
| $L(\theta)$ | Likelihood | Larger |
| $\ell(\theta)=\ln L(\theta)$ | Log likelihood | Larger |
| $-\ell(\theta)$ | Total negative log-likelihood, or NLL | Smaller |
| $J(\theta)=-\ell(\theta)/n$ | Mean NLL per observation | Smaller |

The symbol $\ell$ now denotes a log likelihood. In Chapters 7 and 8 it denoted a single example’s loss. Here we call that individual cost $d_i=-\ln f_\theta(y_i\mid x_i)$ when using the independent product.

A **maximum likelihood estimate**, abbreviated **MLE**, is any allowed parameter setting at which the likelihood is largest. A hat marks a fitted value. The symbol $\in$ means “belongs to.” The operation $\arg\max$ lists the inputs giving the largest value, and $\arg\min$ the inputs giving the smallest.

$$
\hat\theta\in\operatorname*{arg\,max}_{\theta\in\Theta}L(\theta).
$$

Several settings can tie. In some families no allowed setting achieves the best limiting value. It is worth checking both possibilities before trusting a fitted number.

<!-- page -->

### 4.4 Discrete events and continuous measurements

A **likelihood ratio** compares two specified settings $A$ and $B$ on the same record, with $L(\theta_B)>0$.

$$
R=\frac{L(\theta_A)}{L(\theta_B)},\qquad
\ln R=\ell(\theta_A)-\ell(\theta_B).
$$

For a discrete record, $R=2$ means the record has twice the probability under $A$ as under $B$. For a continuous measurement, we compare densities in the same units. We can recover this interpretation from small intervals.

Suppose the recorder reports a value $y$ to the nearest step of width $h>0$. If the underlying measurement is continuous, the recorded value corresponds to an interval. For a parameter setting $\theta$, its exact probability is

$$
P_\theta(h)=\int_{y-h/2}^{y+h/2} f_\theta(t)\,dt.
$$

When the density changes very little over that interval, the rectangle approximation gives $P_\theta(h)\approx h f_\theta(y)$. For two continuous densities at $y$, with $f_{\theta_B}(y)>0$, the ratio tends to the density ratio as the interval shrinks.

$$
\frac{P_{\theta_A}(h)}{P_{\theta_B}(h)}
=\frac{P_{\theta_A}(h)/h}{P_{\theta_B}(h)/h}
\ \longrightarrow\ \frac{f_{\theta_A}(y)}{f_{\theta_B}(y)}.
$$

Each area divided by its width approaches the height at the center. With independent observations and a fixed width $h$, the approximate joint probability is

$$
\prod_{i=1}^n [h f_\theta(y_i)]=h^n\prod_{i=1}^n f_\theta(y_i).
$$

The factor $h^n$ is the same for all settings. This explains why comparing density products is meaningful even though the probability of hitting any real number exactly is zero.

**When to keep the integral.** A display that rounds waits to whole hours could erase most of the timing variation. In that case use the probability of each recorded interval. The density approximation may rank models differently. In the examples we treat the supplied numerical times as exact observations from a continuous model.

<!-- page -->

## 5. Derive the losses step by step

### 5.1 Replace the product with a training objective

Begin with positive mass or density values. Under the independent-row assumption let $a_i=f_\theta(y_i\mid x_i)$ for the moment. Expand the product and take the logarithm.

$$
\begin{aligned}
L(\theta)&=a_1a_2\cdots a_n,\\
\ell(\theta)&=\ln(a_1a_2\cdots a_n)\\
&=\ln a_1+\ln(a_2\cdots a_n)\\
&=\ln a_1+\ln a_2+\cdots+\ln a_n\\
&=\sum_{i=1}^n\ln f_\theta(y_i\mid x_i),\\
J(\theta)&=-\frac{\ell(\theta)}n
=\frac1n\sum_{i=1}^n[-\ln f_\theta(y_i\mid x_i)].
\end{aligned}
$$

The logarithm preserves the ordering of likelihoods. The negative sign reverses it. Division by the same positive $n$ preserves the reversed ordering. Therefore, on the same data and parameter space,

$$
\operatorname*{arg\,max}_\theta L(\theta)
=\operatorname*{arg\,max}_\theta \ell(\theta)
=\operatorname*{arg\,min}_\theta J(\theta).
$$

The equivalence concerns the optimizing settings. It does not make the values or the gradients interchangeable. For example, differentiating the mean gives $1/n$ times the gradient of the total NLL. A step with the same learning rate would be $n$ times larger on the total.

### What may we drop?

Suppose $J(\theta)=a B(\theta)+b$, where $B$ is a candidate loss, $a>0$ and $a,b$ are fixed during the comparison. For any two settings $u,w$,

$$
J(u)-J(w)=a B(u)+b-a B(w)-b=a[B(u)-B(w)].
$$

The signs agree. We can minimize $B$ to find the same fit. We must check this condition again when we add a parameter, compare different families or report a numerical likelihood. A term that is constant within one fit may differ across models.

<!-- page -->

### 5.2 Use the probability chain rule for dependent observations

Let $A,B,C$ be three events describing an ordered record, with positive probabilities for the histories used below. Treat $A\cap B$ as a single event in the multiplication rule of Section 2.

$$
\begin{aligned}
\Pr(A\cap B\cap C)
&=\Pr(A\cap B)\Pr(C\mid A\cap B)\\
&=\Pr(A)\Pr(B\mid A)\Pr(C\mid A\cap B).
\end{aligned}
$$

Repeating that step gives the **probability chain rule**. For a fixed-length sequence of $n$ words, write $y_{<i}$ for the earlier words $y_1,\ldots,y_{i-1}$. The first history is empty. Let $p_\theta(y_i\mid y_{<i})$ be the probability assigned to the next observed word after that history. Then

$$
\begin{aligned}
L(\theta)&=\Pr_\theta(Y_1=y_1,\ldots,Y_n=y_n)\\
&=p_\theta(y_1)p_\theta(y_2\mid y_1)\cdots
p_\theta(y_n\mid y_{<n})\\
&=\prod_{i=1}^n p_\theta(y_i\mid y_{<i}),\\
J(\theta)&=-\frac1n\sum_{i=1}^n\ln p_\theta(y_i\mid y_{<i}).
\end{aligned}
$$

A model that generates one value at a time using earlier values is called **autoregressive**. In training we can supply the actual preceding words and score the next word at each position. This gives the conditional terms in the product above. If the initial words are supplied as context, the product scores the continuation given that context.

**A three-word example.** Suppose a model gives “reset” probability $1/5$ at the start, “my” probability $1/2$ after “reset,” and “password” probability $4/5$ after “reset my.” The probability of that particular three-word prefix is

$$
\frac15\cdot\frac12\cdot\frac45=\frac4{50}=0.08.
$$

Its mean NLL is $-\ln(0.08)/3\approx0.841910$. Multiplying the three separate word frequencies would answer a different question. If the exact end of a message matters, a model can add a special end symbol and score it as well.

<!-- page -->

### 5.3 A flag leads to binary cross-entropy

Message $i$ has a flag $y_i\in\{0,1\}$. The model gives it escalation probability $p_i$ based on $x_i$. For $0<p_i<1$, use the observed label to select the right factor.

$$
f_\theta(y_i\mid x_i)=p_i^{\,y_i}(1-p_i)^{1-y_i}.
$$

When $y_i=1$ this reads $p_i^1(1-p_i)^0=p_i$. When $y_i=0$ it reads $p_i^0(1-p_i)^1=1-p_i$. For independent messages the joint mass is the product of these terms. Take a negative log and average.

$$
\begin{aligned}
J&=-\frac1n\ln\prod_{i=1}^n p_i^{\,y_i}(1-p_i)^{1-y_i}\\
&=-\frac1n\sum_i\ln\left[p_i^{\,y_i}(1-p_i)^{1-y_i}\right]\\
&=-\frac1n\sum_i[\ln(p_i^{\,y_i})+\ln((1-p_i)^{1-y_i})]\\
&=-\frac1n\sum_i[y_i\ln p_i+(1-y_i)\ln(1-p_i)].
\end{aligned}
$$

This is the **binary cross-entropy** of Chapter 7. The probability model determines the loss. We still need a rule for producing the probabilities.

### Keep the score until the last step

A **logit** $z$ for a Bernoulli outcome is the log of its odds $p/(1-p)$. Chapter 7 used the **sigmoid** $p=1/(1+e^{-z})$ to recover the probability. For an escalation the individual loss is

$$
-\ln p=-\ln\left(\frac1{1+e^{-z}}\right)=\ln(1+e^{-z}).
$$

For a non-escalation, first subtract from one.

$$
1-p=\frac{1+e^{-z}-1}{1+e^{-z}}
=\frac{e^{-z}}{1+e^{-z}}=\frac1{1+e^z}.
$$

The last equality multiplies the top and bottom by $e^z$. The loss is now $-\ln(1-p)=\ln(1+e^z)$. These two expressions let us avoid taking the log of a probability that already rounded to zero. Section 7.1 computes both with a stable log-sum function because evaluating a large exponential directly can exceed the computer’s number range.

<!-- page -->

### 5.4 Estimate a shared escalation probability

Suppose all $n$ messages use the same $p$. Let $k=\sum_i y_i$ count the escalations. Since $\sum_i(1-y_i)=n-k$, collecting identical factors gives

$$
L(p)=p^k(1-p)^{n-k},\qquad
\ell(p)=k\ln p+(n-k)\ln(1-p).
$$

First take $0<k<n$. For $0<p<1$, differentiate, remembering that $d(1-p)/dp=-1$.

$$
\begin{aligned}
\ell'(p)&=\frac{k}{p}-\frac{n-k}{1-p}\\
&=\frac{k(1-p)-(n-k)p}{p(1-p)}\\
&=\frac{k-kp-np+kp}{p(1-p)}
=\frac{k-np}{p(1-p)}.
\end{aligned}
$$

The denominator is positive. The numerator vanishes when $k-np=0$, so $np=k$ and $\hat p=k/n$. Below $k/n$ the derivative is positive. Above it the derivative is negative. Each endpoint makes one observed outcome impossible. Thus the fraction of successes is the unique maximum.

If $k=0$, use the original product $L(p)=(1-p)^n$. It decreases as $p$ rises and peaks at 0. If $k=n$, $L(p)=p^n$ peaks at 1. These estimates exist on $[0,1]$. A sigmoid with a finite logit can only produce values strictly inside that interval. For all successes the logit can grow without limit while the loss approaches zero.

### Ordered record or just a tally?

For the four recorded lights $[1,0,1,1]$, the original order contributes one product. If the recorder saved only “three of four,” the zero could occupy any of four positions. These possibilities cannot occur together, so their probabilities add.

$$
\Pr(\text{three of four})=4p^3(1-p).
$$

The factor 4 changes the numerical probability. It is constant in $p$, so the two recording methods yield the same maximizing $p$ under the shared-probability assumption. If each message has its own chance of escalation, the possible orders can have different probabilities. Then the count alone can lose information about the parameters.

<!-- page -->

### 5.5 A single team label leads to categorical cross-entropy

A **categorical variable** takes exactly one of $K$ mutually exclusive values. Number the teams $0,\ldots,K-1$. Let $c_i$ be the recorded team of message $i$ and $p_{ik}$ its predicted probability for team $k$. These probabilities add to one along each row. The **one-hot indicator** $Y_{ik}$ equals 1 when $k=c_i$ and 0 otherwise.

For positive predicted probabilities, only one factor survives the product over classes.

$$
f_\theta(c_i\mid x_i)
=\prod_{k=0}^{K-1}p_{ik}^{Y_{ik}}=p_{i,c_i}.
$$

Apply the negative log to the product over independent messages.

$$
\begin{aligned}
J&=-\frac1n\ln\left(\prod_{i=1}^n\prod_{k=0}^{K-1}p_{ik}^{Y_{ik}}\right)\\
&=-\frac1n\sum_i\sum_k\ln(p_{ik}^{Y_{ik}})\\
&=-\frac1n\sum_i\sum_k Y_{ik}\ln p_{ik}
=-\frac1n\sum_i\ln p_{i,c_i}.
\end{aligned}
$$

This is **categorical cross-entropy**. With earlier words as the input, this same row calculation supplies the factors for a language model in Section 5.2.

Chapter 8’s **softmax** converts a row of real class scores $z_k$ into $p_k=e^{z_k}/\sum_j e^{z_j}$. For one message drop the row index. Subtract $m=\max_j z_j$ from every score, giving $s_j=z_j-m$. This divides numerator and denominator by $e^m$, leaving the probability unchanged. Therefore

$$
\begin{aligned}
-\ln p_c&=-\ln\left(\frac{e^{s_c}}{\sum_j e^{s_j}}\right)\\
&=-\left(s_c-\ln\sum_j e^{s_j}\right)
=\ln\sum_j e^{s_j}-s_c.
\end{aligned}
$$

Every exponent is now nonpositive and at least one is zero. The sum is between 1 and $K$. Even if one small exponential rounds to zero, the original shifted score for the true class is still available.

<!-- page -->

### 5.6 A Gaussian measurement leads to squared error

A **regression** model predicts a numerical response. Let the predicted center for row $i$ be $\mu_i$ and the residual be $r_i=y_i-\mu_i$. Assume that conditional on the inputs, observations are independent and follow Gaussian distributions with those means and a common variance $v=\sigma^2>0$. We take the Gaussian density as the model definition.

$$
f_\theta(y_i\mid x_i)=
\frac1{\sqrt{2\pi v}}\exp\left(-\frac{r_i^2}{2v}\right).
$$

Here $\pi\approx3.14159$ is the circle constant. The front factor makes the total area one. The exponent compares the squared residual with the variance, so a miss of two minutes can be large in one setting and small in another. The distribution allows positive and negative values. That is useful for signed timing errors.

Take the negative logarithm of one density, keeping both factors.

$$
\begin{aligned}
d_i&=-\ln\left[(2\pi v)^{-1/2} e^{-r_i^2/(2v)}\right]\\
&=-\left[\ln\left((2\pi v)^{-1/2}\right)+\ln e^{-r_i^2/(2v)}\right]\\
&=-\left[-\frac12\ln(2\pi v)-\frac{r_i^2}{2v}\right]\\
&=\frac12\ln(2\pi v)+\frac{r_i^2}{2v}.
\end{aligned}
$$

Average the terms. The first appears $n$ times. The **mean squared error**, or MSE, is $\frac1n\sum_i r_i^2$.

$$
\begin{aligned}
J&=\frac1n\left[\frac n2\ln(2\pi v)+\frac1{2v}\sum_i r_i^2\right]\\
&=\frac12\ln(2\pi v)+\frac{1}{2v}\operatorname{MSE}.
\end{aligned}
$$

With fixed shared variance the first term is constant and $1/(2v)>0$ is fixed. Section 5.1 now says that minimizing MSE fits exactly the same mean parameters as maximizing this Gaussian likelihood. We assumed a shape for the measurement errors. We did not have to assume that the input features themselves follow a Gaussian distribution.

<!-- page -->

### 5.7 Fit the center and see why variance matters

Suppose one constant $\mu$ is used for every row. Define the sample mean $\bar y=(1/n)\sum_i y_i$. Subtract and add this number inside each residual, then expand the square.

$$
\begin{aligned}
\sum_i(y_i-\mu)^2
&=\sum_i[(y_i-\bar y)+(\bar y-\mu)]^2\\
&=\sum_i(y_i-\bar y)^2
+2(\bar y-\mu)\sum_i(y_i-\bar y)
+n(\bar y-\mu)^2.
\end{aligned}
$$

The middle sum is $\sum_i y_i-n\bar y=0$. Therefore

$$
\operatorname{MSE}(\mu)
=\frac1n\sum_i(y_i-\bar y)^2+(\bar y-\mu)^2.
$$

The first term is fixed. The final square is nonnegative and vanishes only at $\mu=\bar y$. This proves that the sample mean is the best shared center for any common positive variance.

### What if the variances are known but different?

Write $v_i>0$ for the known variance on row $i$. Taking the same individual log densities gives

$$
J(\mu)=\frac1{2n}\sum_i \ln(2\pi v_i)
+\frac1{2n}\sum_i\frac{(y_i-\mu)^2}{v_i}.
$$

Differentiate with respect to $\mu$. The first sum has derivative zero.

$$
\begin{aligned}
J'(\mu)
&=\frac1{2n}\sum_i\frac{2(\mu-y_i)}{v_i}\\
&=\frac1n\left(\mu\sum_i\frac1{v_i}-\sum_i\frac{y_i}{v_i}\right).
\end{aligned}
$$

Setting this to zero and dividing by the positive sum of inverse variances yields

$$
\hat\mu=\frac{\sum_i y_i/v_i}{\sum_i1/v_i}.
$$

The derivative increases with $\mu$ because its slope is $(1/n)\sum_i 1/v_i>0$, so this is a minimum. An observation with twice the standard deviation has four times the variance and receives one quarter of the weight. A single unweighted MSE no longer describes this fit.

<!-- page -->

### 5.8 Learn a common variance

Keep the mean predictions fixed for now. Write $M=(1/n)\sum_i r_i^2$. We will minimize the full mean NLL over $v>0$.

$$
\begin{aligned}
J(v)&=\frac12\ln(2\pi)+\frac12\ln v+\frac M2 v^{-1},\\
J'(v)&=0+\frac1{2v}+\frac M2(-v^{-2})\\
&=\frac1{2v}-\frac{M}{2v^2}
=\frac{v-M}{2v^2}.
\end{aligned}
$$

If $M>0$, the derivative is negative for $v<M$ and positive for $v>M$. Thus

$$
\hat v=M=\frac1n\sum_i(y_i-\mu_i)^2,\qquad
\hat\sigma=\sqrt M.
$$

The square root is the **root mean squared error**, often called RMSE. The division by $n$ comes from the likelihood. A different statistical goal, such as making a variance estimate correct on average across repeated samples with an estimated mean, can lead to a different divisor.

**Can we fit mean and variance in either order?** At every fixed $v>0$ the best mean parameters minimize $M$. Pick any such fit and call its minimum $M_*$. If $M_*>0$, substitute $v=M_*$ to get the best joint value.

$$
J_*=\frac12\ln(2\pi M_*)+\frac{M_*}{2M_*}
=\frac12[\ln(2\pi M_*)+1].
$$

No other mean choice could lower $J$ at the same $v$, and no other $v$ could improve this choice of mean. This reasoning assumes the mean and variance can be set independently.

**The exact-fit exception.** When every residual is zero, $M_*=0$ and $J(v)=\tfrac12\ln(2\pi v)$. As $v$ approaches zero from above, this tends to $-\infty$. Every strictly positive variance can be improved by a smaller one. The Gaussian family requires positive variance, so no maximum is attained. A lower bound based on a real measurement limit would change the admissible model. It would also change the optimization problem.

<!-- page -->

### 5.9 Why declaring more uncertainty has a price

If we kept only $M/(2v)$ and allowed $v$ to grow, the cost for any fixed $M>0$ would tend to zero. The missing term $\tfrac12\ln(2\pi v)$ rises when the distribution widens. It represents the lower height of a wider density.

Consider residuals with mean square $M=4$ squared minutes. Substitute $v=\sigma^2$ and use $\ln(\sigma^2)=2\ln\sigma$ for $\sigma>0$. The mean loss becomes

$$
J(\sigma)=\frac12\ln(2\pi)+\ln\sigma+\frac{2}{\sigma^2}.
$$

![For mean squared residual 4, Gaussian mean NLL falls to its minimum at standard deviation 2 minutes and then increases.](figures/ch09-spread.svg)

| $\sigma$ in minutes | $\tfrac12\ln(2\pi)+\ln\sigma$ | $2/\sigma^2$ | Mean NLL |
|--:|--:|--:|--:|
| 1 | 0.918939 | 2 | 2.918939 |
| 2 | 1.612086 | 0.5 | 2.112086 |
| 4 | 2.305233 | 0.125 | 2.430233 |

Doubling the standard deviation from 1 to 2 adds $\ln2$ to the first column of costs but saves $2-0.5=1.5$ in the second. Doubling it again still adds $\ln2$ but saves only $0.5-0.125=0.375$. Only the first trade is worthwhile.

A model that predicts a separate variance for each input faces the same tradeoff. If it can match an individual label perfectly and shrink that one variance freely, the exact-fit issue can reappear for a single row.

<!-- page -->

### 5.10 Differentiate a line and its log variance

Let $X$ have $n$ rows and $d$ columns. For feature $j$ in row $i$ use $X_{ij}$. Its adjustable coefficient is $\beta_j$. The predicted mean is $\mu_i=\sum_{j=1}^d X_{ij}\beta_j$. Let $s=\ln v$ denote the log of the numerical variance in our chosen units. Storing a real number $s$ and using $v=e^s$ keeps the variance positive in exact arithmetic.

With $r_i=y_i-\mu_i$ and $M=(1/n)\sum_i r_i^2$,

$$
J(\beta,s)=\frac12\ln(2\pi)+\frac s2+\frac12 e^{-s}M.
$$

Vary one coefficient $\beta_j$ while holding $s$ fixed. In the sum for $\mu_i$ only the term $X_{ij}\beta_j$ changes. Thus $\partial\mu_i/\partial\beta_j=X_{ij}$ and $\partial r_i/\partial\beta_j=-X_{ij}$. By the chain rule,

$$
\begin{aligned}
\frac{\partial M}{\partial\beta_j}
&=\frac1n\sum_i 2r_i\frac{\partial r_i}{\partial\beta_j}
=-\frac2n\sum_i r_i X_{ij},\\
\frac{\partial J}{\partial\beta_j}
&=\frac12 e^{-s}\left(-\frac2n\sum_i r_i X_{ij}\right)
=-\frac1{nv}\sum_i X_{ij}r_i.
\end{aligned}
$$

Write $\nabla_\beta J$ for the vector containing these derivatives. Since column $j$ of $X$ is row $j$ of its transpose, $\nabla_\beta J=-X^\top r/(nv)$.

Now hold the coefficients fixed. None of the residuals depends on $s$. Differentiating $e^{-s}$ contributes a minus sign.

$$
\begin{aligned}
\frac{\partial J}{\partial s}
&=\frac12+\frac M2 e^{-s}(-1)\\
&=\frac12-\frac{M}{2v}
=\frac12\left(1-\frac Mv\right).
\end{aligned}
$$

When $M>v$, the last derivative is negative. Subtracting it increases $s$, which raises $v$. When $M<v$, it lowers $s$. These derivatives use the current line and variance together. Compute both before changing either parameter.

<!-- page -->

### 5.11 A Laplace measurement leads to absolute error

A **Laplace distribution** has a center $\mu$ and positive scale $b$. Its density is

$$
f(y\mid\mu,b)=\frac1{2b}\exp\left(-\frac{|y-\mu|}{b}\right).
$$

The absolute value $|r|$ is $r$ for $r\ge0$ and $-r$ otherwise. A Gaussian exponent contains the square of the distance from the center. The Laplace exponent contains its absolute distance. For very large distances, the square grows faster. A Laplace model can therefore give more density to unusually large errors.

**Check the factor $2b$.** Before scaling to total area one, the two sides of this curve are mirror images. Put $u=|y-\mu|$ for distance from the center. Each side contributes

$$
\int_0^\infty e^{-u/b}\,du
=\left[-b e^{-u/b}\right]_0^\infty=0-(-b)=b.
$$

The bracket means evaluate the antiderivative at the upper limit and subtract its value at the lower limit. Differentiating $-b e^{-u/b}$ gives $(-b)(-1/b)e^{-u/b}=e^{-u/b}$, and the exponential tends to zero at infinity. Both sides together have area $2b$. Dividing by $2b$ gives area one.

**Take the negative log.** With predicted centers $\mu_i$ and the same $b$ for every row,

$$
\begin{aligned}
d_i&=-\ln[(2b)^{-1}e^{-|y_i-\mu_i|/b}]\\
&=-[-\ln(2b)-|y_i-\mu_i|/b]\\
&=\ln(2b)+|y_i-\mu_i|/b,\\
J&=\ln(2b)+\frac1b\left(\frac1n\sum_i |y_i-\mu_i|\right).
\end{aligned}
$$

The parenthesized term is the **mean absolute error**, or MAE. For fixed $b>0$, minimizing MAE maximizes this likelihood. The coefficient multiplying MAE is $1/b$. Treating $b$ as a variance would give the wrong units because $b$ itself is measured in the same units as the response.

<!-- page -->

### 5.12 Fit a Laplace center and scale

Suppose every row uses the same center $\mu$. Order the observations from smallest to largest. A **median** is a middle value, with at least half the observations at or below it and at least half at or above it. An even number of observations can have an interval of medians.

Pair the smallest observation with the largest, then the second smallest with the second largest, and continue inward. For one pair $u\le w$ examine $|u-\mu|+|w-\mu|$.

| Location of $\mu$ | Pair cost |
|:--|:--|
| $\mu<u$ | $u-\mu+w-\mu=(w-u)+2(u-\mu)$ |
| $u\le\mu\le w$ | $\mu-u+w-\mu=w-u$ |
| $\mu>w$ | $\mu-u+\mu-w=(w-u)+2(\mu-w)$ |

Each pair costs least anywhere between its endpoints. The innermost interval lies inside every outer interval. For an even sample, any center in that innermost interval minimizes all pairs together. For an odd sample, the unpaired middle observation adds its absolute distance to $\mu$. Putting $\mu$ at that observation makes the extra cost zero while preserving every pair minimum. This proves the median rule.

Now hold the centers fixed. Let $A=(1/n)\sum_i |y_i-\mu_i|$. For $b>0$,

$$
\begin{aligned}
J(b)&=\ln2+\ln b+A b^{-1},\\
J'(b)&=\frac1b-A b^{-2}=\frac{b-A}{b^2}.
\end{aligned}
$$

For $A>0$ the derivative changes from negative to positive at $\hat b=A$. As in the Gaussian case, fitting the centers first works because the same centers minimize the loss at every common positive scale. The best joint loss is $\ln(2A)+A/A=\ln(2A)+1$. If $A=0$, shrinking $b$ toward zero drives the loss down without a finite optimum.

**Which center should I report?** The fitted Gaussian constant is the sample mean. A fitted Laplace constant is a sample median. These are different answers to the question “where is the center?” A long delay can pull the mean far from the middle of the ordered observations.

<!-- page -->

### 5.13 A count leads to the Poisson loss

A count takes values $0,1,2,\ldots$. A **Poisson distribution** assigns mass to these values using a positive expected count $\lambda$ for a specified interval. Its variance also equals $\lambda$. This ties its spread to its mean, an assumption worth checking when counts come in bursts.

Write $y!=1\cdot2\cdots y$ for the factorial of a positive integer and set $0!=1$. The probability mass is

$$
\Pr(Y=y\mid\lambda)=\frac{e^{-\lambda}\lambda^y}{y!}.
$$

For row $i$ let $\lambda_i$ be the expected count for its interval. Apply the log rules to the observed mass.

$$
\begin{aligned}
d_i&=-\ln\left(\frac{e^{-\lambda_i}\lambda_i^{y_i}}{y_i!}\right)\\
&=-[-\lambda_i+y_i\ln\lambda_i-\ln(y_i!)]\\
&=\lambda_i-y_i\ln\lambda_i+\ln(y_i!).
\end{aligned}
$$

If $t_i=\ln\lambda_i$ is a real-valued model output, $\lambda_i=e^{t_i}$ and $d_i=e^{t_i}-y_i t_i+\ln(y_i!)$. Differentiating gives $e^{t_i}-y_i=\lambda_i-y_i$. The factorial term drops out of this derivative but still belongs in a reported full NLL.

For $n$ independent equal-length intervals with a common $\lambda$, let $S_y=\sum_i y_i$ be the total count. Grouping terms gives

$$
\begin{aligned}
nJ(\lambda)&=n\lambda-S_y\ln\lambda+\sum_i\ln(y_i!),\\
\frac{d(nJ)}{d\lambda}
&=n-\frac{S_y}{\lambda}
=\frac{n\lambda-S_y}{\lambda}.
\end{aligned}
$$

When $S_y>0$, the derivative is negative below $S_y/n$ and positive above it. Thus $\hat\lambda=S_y/n$. With no events the total NLL is $n\lambda$. Allowing zero as a limiting model puts all probability on count zero. If we require $\lambda>0$, the best value can only be approached. Exercise 6 handles different interval lengths.

<!-- page -->

### 5.14 What changes if we switch units?

For a continuous time $Y$ in minutes let $U=cY$ denote the same time in a finer unit with conversion factor $c>0$. For seconds, $c=60$. Let $f_Y$ and $f_U$ be the corresponding densities. A small interval of width $h$ near $u$ in the new units has width $h/c$ near $u/c$ in minutes. Its probability is the same in both systems. At points of continuity,

$$
\begin{aligned}
f_U(u)
&=\lim_{h\to0^+}\frac{\Pr(u\le U\le u+h)}h\\
&=\lim_{h\to0^+}\frac{\Pr(u/c\le Y\le u/c+h/c)}{h/c}\frac1c\\
&=\frac1c f_Y(u/c).
\end{aligned}
$$

The notation $h\to0^+$ means shrinking the width through positive values. Substitute an observed $u_i=cy_i$.

$$
-\ln f_U(cy_i)=-\ln[f_Y(y_i)/c]=-\ln f_Y(y_i)+\ln c.
$$

Every continuous NLL increases by the same $\ln c$ after this consistent change. The total changes by $n\ln c$. The mean changes by $\ln c$. The difference between two models’ mean losses is unchanged, provided both predictions and measurements were converted. A Gaussian mean scales by $c$ and its variance by $c^2$ because the deviations are squared.

### A checklist for comparing models

| Proposed comparison | What must stay aligned |
|:--|:--|
| Two fitted settings | Same recorded cases and outcome definition |
| Two continuous densities | Same units, full normalization in each |
| Ordered events and a count | Same observation process before comparing values |
| Validation or test losses | Same held-out cases, same reduction to a mean or total |

A negative continuous NLL can be valid. A narrow density can rise above one, and the log of a number above one is positive. With a discrete mass the probability cannot exceed one, so its negative log cannot be negative.

> A high likelihood tells us that the recorded data fit a model well relative to alternatives on the same scale. It cannot by itself show that the assumed distribution is correct or that the fitted setting will work on new data.

<!-- page -->

### 5.15 Can Huber loss come from a density too?

Chapter 6 introduced a third regression loss. We can work backward from that loss to build a density. Let $\tau>0$ be a fixed reference scale in the units of $y$. Divide the residual by that scale to get the dimensionless quantity $u=(y-\mu)/\tau$. For a fixed threshold $\delta>0$ in these scaled units, the **Huber penalty** is

$$
H_\delta(u)=
\begin{cases}
u^2/2 & \text{if } |u|\le\delta,\\
\delta|u|-\delta^2/2 & \text{if } |u|>\delta.
\end{cases}
$$

Turn small costs into large positive heights by using $e^{-H_\delta(u)}$. To make this a density, find its total area $Z_\delta$. The curve is symmetric. Split the positive half at $\delta$ and double it.

$$
Z_\delta=2\int_0^\delta e^{-u^2/2}\,du
+2\int_\delta^\infty e^{-\delta u+\delta^2/2}\,du.
$$

The first integral is positive and at most $\delta$, since its integrand is at most one. For the second integral factor out $e^{\delta^2/2}$ and integrate the exponential.

$$
\begin{aligned}
\int_\delta^\infty e^{-\delta u+\delta^2/2}\,du
&=e^{\delta^2/2}\left[-\frac{e^{-\delta u}}{\delta}\right]_\delta^\infty\\
&=e^{\delta^2/2}\frac{e^{-\delta^2}}{\delta}
=\frac{e^{-\delta^2/2}}{\delta}.
\end{aligned}
$$

Thus $0<Z_\delta<\infty$. Converting to $y=\mu+\tau u$ gives $dy=\tau\,du$, so the area in the original units is $\tau Z_\delta$. Divide by that area and take the negative log.

$$
f(y\mid\mu)=\frac{e^{-H_\delta((y-\mu)/\tau)}}{\tau Z_\delta},
\qquad d=H_\delta((y-\mu)/\tau)+\ln\tau+\ln Z_\delta.
$$

For fixed $\tau,\delta$ the last two terms are constants. In fact $\tau^2 H_\delta(r/\tau)=H_{\tau\delta}(r)$ by substituting into both branches. This recovers Chapter 6’s loss with threshold $\tau\delta$ in the original units, up to a positive multiplier. If the threshold changes, $Z_\delta$ changes too. A comparison of full likelihoods must include it.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — recover the missing dial setting

**Question.** The lights in Section 3 read $[1,0,1,1]$. How much better does the best dial setting explain this record than a fair coin would? Does a dial set at 0.9 do better still?

**Step 1. Write the factors.** Given a shared chance $p$, one light is dark and three are red. Independence gives $L(p)=p(1-p)pp=p^3(1-p)$. The shared-probability estimate from Section 5.4 is $\hat p=3/4$.

**Step 2. Compare actual settings.** Keep the recorded order fixed.

| Setting $p$ | Likelihood | Mean NLL |
|--:|:--|--:|
| $1/2$ | $(1/2)^3(1/2)=1/16$ | $0.693147$ |
| $3/4$ | $(3/4)^3(1/4)=27/256$ | $0.562335$ |
| $0.9$ | $0.9^3(0.1)=0.0729$ | $0.654667$ |

For example, the middle row has total log likelihood

$$
\ell(3/4)=\ln(27/256)=3\ln(3/4)+\ln(1/4)
\approx-2.249341.
$$

The mean NLL is $-(-2.249341)/4\approx0.562335$. The 0.9 setting puts more probability on every red light. Its penalty on the one dark light outweighs that gain.

**Step 3. Compare by a ratio.** The best setting versus the fair coin gives

$$
R=\frac{27/256}{1/16}=\frac{27\cdot16}{256}
=\frac{27}{16}=1.6875.
$$

Its log likelihood advantage is $\ln R\approx0.523248$ nats. Equivalently, the four-row total loss falls by $4(0.693147-0.562335)\approx0.523248$ nats.

**Interpretation.** The ordered record has 1.6875 times the probability under the fitted setting that it has under the fair coin. Four messages provide limited evidence about future shifts. The ratio compares how the two specified settings describe these data.

<!-- page -->

### Example 2 · Easy to medium — read a team sequence

**Question.** The desk uses the team order Billing, Access, Delivery. For three independent messages it reports the following probabilities. How much probability does it give the recorded sequence of correct teams? Does it outperform a uniform forecast on these cases?

| Message | Billing | Access | Delivery | Correct team |
|--:|--:|--:|--:|:--|
| 1 | $2/6$ | $1/6$ | $3/6$ | Billing |
| 2 | $1/6$ | $4/6$ | $1/6$ | Access |
| 3 | $3/6$ | $2/6$ | $1/6$ | Delivery |

**Step 1. Pick the entry named by each label.** The observed indices are $0,1,2$. The corresponding probabilities are $2/6=1/3$, $4/6=2/3$ and $1/6$.

**Step 2. Form the likelihood.**

$$
L=\frac13\cdot\frac23\cdot\frac16
=\frac2{54}=\frac1{27}.
$$

The largest entries would give $1/2,2/3,1/2$. Their product describes a different sequence, Delivery, Access, Billing. It would give too much credit to the actual forecast.

**Step 3. Add the costs and average.**

$$
\begin{aligned}
-\ell&=-\ln(1/3)-\ln(2/3)-\ln(1/6)\\
&=\ln3+\ln(3/2)+\ln6\\
&=\ln[3(3/2)6]=\ln27\approx3.295837,\\
J&=\ln27/3=\ln(3^3)/3=\ln3\approx1.098612.
\end{aligned}
$$

**Step 4. Explain the tie.** A uniform forecast gives every observed team $1/3$. Its likelihood is $(1/3)^3=1/27$ as well. Compared with uniform, this router assigns the first answer the same probability, the second twice as much and the third half as much. The changes cancel exactly in the product.

The forecast rows differ, even though the average loss ties. If you want to know where the models disagree, keep the individual terms alongside the mean.

<!-- page -->

### Example 3 · Medium — a quiet hour is evidence too

**Question.** The desk records $0,1,2,5$ new messages over four distinct hours. Fit an independent Poisson model with one common expected count per hour. Check the result against a model expecting one.

**Step 1. Estimate the mean.** The count sum is $0+1+2+5=8$, so $\hat\lambda=8/4=2$ messages per hour. The other model uses $\lambda=1$.

**Step 2. Keep the factorials.** For a given count $y$ at rate 2 the loss is $2-y\ln2+\ln(y!)$. We have $0!=1$, $1!=1$, $2!=2$ and $5!=5\cdot4\cdot3\cdot2\cdot1=120$.

| Count | Calculation | NLL |
|--:|:--|--:|
| 0 | $2-0+\ln1$ | $2.000000$ |
| 1 | $2-\ln2+\ln1$ | $1.306853$ |
| 2 | $2-2\ln2+\ln2$ | $1.306853$ |
| 5 | $2-5\ln2+\ln120$ | $3.321756$ |

Adding the four expressions gives $8-8\ln2+\ln(1\cdot1\cdot2\cdot120)$. Hence $J(2)=(8-8\ln2+\ln240)/4\approx1.983865$.

**Step 3. Compare the two fits.** Rather than recomputing all four masses, group the terms for any common $\lambda$.

$$
\begin{aligned}
\ell(\lambda)&=-4\lambda+8\ln\lambda-\ln240,\\
\ell(2)-\ell(1)
&=(-8+8\ln2-\ln240)-(-4+8\ln1-\ln240)\\
&=-4+8\ln2\approx1.545177.
\end{aligned}
$$

The difference is positive, so the fitted setting gives greater likelihood. The factorials canceled because the observed counts stayed fixed.

**Step 4. Check the empty hour.** Omitting the zero count would suggest $8/3$ messages per hour. That estimates a different quantity, the sample average among hours with at least one message. A staffing model for all four hours needs the empty hour too.

<!-- page -->

### Example 4 · Medium — same forecast, different uncertainty

**Question.** Two systems predict the same reply time on each of four independent messages. The signed residuals in minutes are $[-2,2,-2,2]$. The first system forecasts standard deviation 1 minute and the second 2 minutes, both Gaussian. Compare their timing errors and the likelihood ratio.

**Step 1. Check the common MSE.**

$$
M=\frac{(-2)^2+2^2+(-2)^2+2^2}{4}
=\frac{16}{4}=4.
$$

Both systems have RMSE $\sqrt4=2$ minutes. They are indistinguishable by squared error.

**Step 2. Square the standard deviations before substitution.** They are $v_A=1^2=1$ and $v_B=2^2=4$. The mean costs are

$$
\begin{aligned}
J_A&=\tfrac12\ln(2\pi)+\frac4{2(1)}
=\tfrac12\ln(2\pi)+2,\\
J_B&=\tfrac12\ln(2\pi\cdot4)+\frac4{2(4)}\\
&=\tfrac12\ln(2\pi)+\ln2+\tfrac12.
\end{aligned}
$$

Thus $J_A-J_B=2-\ln2-1/2=1.5-\ln2\approx0.806853$. The second system has the lower mean NLL.

**Step 3. Go from means to a joint density ratio.** Since $\ell=-4J$ on these four rows,

$$
\begin{aligned}
\ln(L_B/L_A)&=\ell_B-\ell_A=4(J_A-J_B)=6-4\ln2,\\
L_B/L_A&=e^{6-4\ln2}=\frac{e^6}{2^4}\approx25.2143.
\end{aligned}
$$

The density product is about 25 times larger under the second system. It accounts better for the size of the errors, even though its point predictions are identical.

**Step 4. Change to seconds.** All errors and both standard deviations multiply by 60. Each variance multiplies by $60^2$. The term $M/(2v)$ stays the same, while $\tfrac12\ln(60^2)=\ln60$ is added to each mean NLL. The difference and therefore the ratio remain unchanged.

<!-- page -->

### Example 5 · Hard — a constant reverses the comparison

**Question.** Five independent replies arrive $[0,1,2,3,14]$ minutes relative to the target time. Fit a Gaussian and a Laplace distribution, each with a single center and its own spread. Which gives greater likelihood? What if a program omits the Gaussian constant?

**Step 1. Fit the Gaussian.** Add the observations and divide by five.

$$
\hat\mu_G=\frac{0+1+2+3+14}{5}=\frac{20}{5}=4.
$$

Subtracting 4 gives residuals $[-4,-3,-2,-1,10]$. Squaring and averaging gives

$$
\hat v=\frac{16+9+4+1+100}{5}=\frac{130}{5}=26.
$$

At this optimum $M/(2\hat v)=26/52=1/2$. The full Gaussian mean NLL is $J_G=\tfrac12\ln(2\pi)+\tfrac12\ln26+\tfrac12\approx3.047987$.

**Step 2. Fit the Laplace distribution.** The middle observation is 2. The absolute deviations around 2 are $[2,1,0,1,12]$, so

$$
\hat\mu_L=2,\qquad
\hat b=\frac{2+1+0+1+12}{5}=\frac{16}{5}=3.2.
$$

The mean NLL is $J_L=\ln(2\cdot3.2)+3.2/3.2=\ln6.4+1\approx2.856298$. The Laplace model gives the smaller cost on this sample.

**Step 3. Reproduce the misleading result.** Omitting only $\tfrac12\ln(2\pi)$ from the Gaussian cost gives

$$
J_G^{\text{short}}=\tfrac12\ln26+\tfrac12
\approx2.129048<2.856298.
$$

The order has reversed. Subtracting the same constant from every candidate Gaussian setting leaves its fitted parameters alone. Subtracting it from only one side of a comparison between families gives an unfair advantage.

**Step 4. Limit the claim.** The long delay of 14 minutes pulls the fitted Gaussian center to 4. The Laplace center stays at 2. We have compared how well each family fits these five observations. Deciding which model predicts future replies more reliably requires new data.

<!-- page -->

### Example 6 · Hard — fit a line and its uncertainty together

**Question.** The desk sets a 30-minute target. If a reply takes $t$ minutes, store $y=t-30$, so negative values mean early replies. The queue is marked quiet or busy when each message arrives. Assume independent Gaussian observations with mean $\mu_i=a+w x_i$ and one common variance $v$.

| Queue | $x$ | Observed $y$ in minutes |
|:--|--:|:--|
| Quiet | $-1$ | $-3,-3,-1,-1$ |
| Busy | $1$ | $1,1,7,7$ |

Find all three fitted quantities, the minimum mean NLL and the first gradient step from $a=w=\ln v=0$ with learning rate 0.2.

**Step 1. Find the two best centers.** The two possible predictions are $a-w$ and $a+w$. We can set both freely. Indeed if the desired predictions are $u$ and $h$, adding the equations $a-w=u$ and $a+w=h$ gives $2a=u+h$. Subtracting the first from the second gives $2w=h-u$. Any two centers therefore correspond to a line.

For every fixed common variance each group minimizes its squared error at its mean. Use the group sums.

$$
\begin{aligned}
\hat\mu_{\rm quiet}&=\frac{-3-3-1-1}{4}=\frac{-8}{4}=-2,\\
\hat\mu_{\rm busy}&=\frac{1+1+7+7}{4}=\frac{16}{4}=4.
\end{aligned}
$$

**Step 2. Recover the line.** Substitute those results into the two equations.

$$
\begin{aligned}
a-w&=-2,\qquad a+w=4,\\
2a&=-2+4=2,\qquad a=1,\\
2w&=4-(-2)=6,\qquad w=3.
\end{aligned}
$$

Adding back the target, the two estimated reply times are $30-2=28$ and $30+4=34$ minutes. A one-unit change in $x$ raises the mean by 3 minutes. The actual change from $-1$ to $1$ spans two units, so it raises the predicted time by 6 minutes.

<!-- page -->

### Example 6 continued · Fit the noise and take a step

**Step 3. Compute the residuals.** Subtract $-2$ in the quiet group and 4 in the busy group.

| Queue | Residuals | Sum of squares | Mean square |
|:--|:--|--:|--:|
| Quiet | $-1,-1,1,1$ | $4(1)=4$ | $4/4=1$ |
| Busy | $-3,-3,3,3$ | $4(9)=36$ | $36/4=9$ |

The common variance estimate uses all eight residuals. Thus

$$
\begin{aligned}
\hat v&=(4+36)/8=5,\qquad \hat s=\ln5\approx1.609438,\\
J_*&=\tfrac12\ln(2\pi\cdot5)+\frac{5}{2\cdot5}
=\tfrac12[\ln(10\pi)+1]\approx2.223657.
\end{aligned}
$$

**Step 4. Start over at zero.** The starting means are zero and $v=e^0=1$, so $r=y$. We need three sums.

$$
\begin{aligned}
\sum_i r_i&=-8+16=8,\\
\sum_i x_i r_i&=(-1)(-8)+(1)(16)=24,\\
\sum_i r_i^2&=9+9+1+1+1+1+49+49=120.
\end{aligned}
$$

The initial mean square is $120/8=15$. Apply the derivatives from Section 5.10.

$$
\begin{aligned}
\frac{\partial J}{\partial a}&=-8/(8\cdot1)=-1,\\
\frac{\partial J}{\partial w}&=-24/(8\cdot1)=-3,\\
\frac{\partial J}{\partial s}&=\tfrac12(1-15/1)=-7.
\end{aligned}
$$

**Step 5. Update simultaneously.** With learning rate $0.2$, the new vector is $[0,0,0]-0.2[-1,-3,-7]=[0.2,0.6,1.4]$. The new variance is $e^{1.4}\approx4.0552$. This is our first checkpoint. The line is still far from its eventual setting of $[1,3]$.

> **Question for the project.** The shared estimate of 5 averages group mean squares of 1 and 9. Is there enough evidence to give each queue its own estimate of spread?

<!-- page -->

## 7. Python · From a likelihood to a working fit

### 7.1 NumPy from scratch · Work in log space

Use one notebook and run the Python blocks in order. We need NumPy, a CPU installation of PyTorch and Python’s standard `math` module. We use synthetic data throughout. The timing measurements are already expressed in minutes relative to the 30-minute target.

We will keep one negative log-likelihood (NLL) per row until we explicitly take a sum or mean. Arrays have a **shape**, the list of their dimension lengths. A nonempty vector has shape `(n,)` with $n>0$. The following helper rejects a column of shape `(n, 1)`. Subtracting such a column from a vector would quietly compare every row with every other row.

```python
import math
import numpy as np

def vector(a, size=None):
    v = np.asarray(a)
    if v.ndim != 1 or v.size == 0 or v.dtype.kind not in "iuf":
        raise ValueError("Expected a nonempty real vector")
    if size is not None and len(v) != size:
        raise ValueError("Wrong vector length")
    v = v.astype(np.float64)
    if not np.isfinite(v).all():
        raise ValueError("Expected finite numbers")
    return v

def binary_nll(z, y):
    z = vector(z)
    y = vector(y, len(z))
    if not ((y == 0) | (y == 1)).all():
        raise ValueError("Use binary labels")
    return np.logaddexp(0., np.where(y == 1, -z, z))
```

The letters `iuf` admit signed integers, unsigned integers and real floating-point numbers. We convert to 64-bit floating point before arithmetic. `np.isfinite` excludes infinities and NaN, a special marker for an undefined number.

`np.where` chooses $-z$ for a success and $z$ for a failure. For real inputs $a,b$, `np.logaddexp(a, b)` computes $\ln(e^a+e^b)$ while avoiding the large intermediate exponential. Since $e^0=1$, our last line implements the two cases of Section 5.

<!-- page -->

### 7.2 NumPy · Check the ordered record

For $p=3/4$ the odds are 3, so a constant logit of $\ln3$ gives the fitted probability. `np.full` makes a vector containing repeated copies of a number. Compare the sum of the losses to the likelihood of this particular sequence.

```python
flags = np.array([1, 0, 1, 1])
z = np.full(len(flags), np.log(3.))
terms = binary_nll(z, flags)
print(terms.round(6))
print(round(float(terms.mean()), 6))
np.testing.assert_allclose(np.exp(-terms.sum()), 27/256)

extreme = binary_nll([1000., -1000., 0.], [0, 1, 0])
print(extreme.round(6))
np.testing.assert_allclose(extreme, [1000., 1000., np.log(2)])
```

Expected output

```text
[0.287682 1.386294 0.287682 0.287682]
0.562335
[1.00000e+03 1.00000e+03 6.93147e-01]
```

At a logit of $1000$, a stored sigmoid can round to one. With label zero that would require $\ln(1-1)$. Keeping the logit until the loss is evaluated gives the finite answer 1,000.

### A test that the product fails

Give each observed label probability $1/2$ in a batch of 2,000. We know the product is positive, however tiny. The exact mean NLL is $\ln2$.

```python
half = np.full(2000, 0.5)
product = half.prod()
total_log = np.log(half).sum()
print(float(product), round(float(total_log), 6))
np.testing.assert_allclose(-total_log / len(half), np.log(2))
```

Expected output

```text
0.0 -1386.294361
```

Taking the log of the computed product cannot restore the lost digits. Summing logs first preserves the value we need for comparison. Converting a total back to a probability, as we did with the four flags, is only useful when that probability is representable.

<!-- page -->

### 7.3 NumPy · Select one class per row

A score matrix has shape `(n, K)` for $n$ messages and $K$ possible teams. We subtract each row’s maximum, then sum across its class entries along axis 1. `keepdims=True` keeps the maximum in a column so that each row receives its own shift.

```python
def class_nll(scores, labels):
    a, c = np.asarray(scores), np.asarray(labels)
    if a.ndim != 2 or a.dtype.kind not in "iuf":
        raise ValueError("Use a real score matrix")
    n, K = a.shape
    if n == 0 or K < 2 or not np.isfinite(a).all():
        raise ValueError("Need finite scores, n >= 1 and K >= 2")
    if c.shape != (n,) or c.dtype.kind not in "iu":
        raise ValueError("Use one integer class index per row")
    if (c < 0).any() or (c >= K).any():
        raise ValueError("Invalid class")
    a = a.astype(np.float64)
    s = a - a.max(axis=1, keepdims=True)
    return np.log(np.exp(s).sum(axis=1)) - s[np.arange(n), c]

scores = np.log([[2., 1., 3.], [1., 4., 1.], [3., 2., 1.]])
teams = np.array([0, 1, 2])
ce = class_nll(scores, teams)
print(ce.round(6))
print(round(float(ce.sum()), 6))
np.testing.assert_allclose(ce.sum(), np.log(27.))
np.testing.assert_allclose(class_nll([[1000, 0, -1000]], [2]),
                           [2000.])
```

Expected output

```text
[1.098612 0.405465 1.791759]
3.295837
```

`np.arange(n)` builds the row positions from 0 through $n-1$. Pairing them with `c` picks the score of the recorded team on each row. We reproduce Example 2 without multiplying three probabilities. All three labels have the same weight in the sum, even though their individual costs differ.

<!-- page -->

### 7.4 NumPy · Keep every density term

The Gaussian function below takes a positive **variance** for each row. The Laplace function takes a positive **scale** for each row. A single number can also be used for all rows. We give that number its own copy at each position to avoid accidental changes of shape.

```python
def positive_rows(value, n):
    a = np.asarray(value)
    if a.ndim == 0:
        a = np.full(n, a)
    a = vector(a, n)
    if (a <= 0).any():
        raise ValueError("All scales or variances must be positive")
    return a

LOG_2PI = np.log(2*np.pi)

def normal_nll(y, mu, v):
    y = vector(y)
    r = y - vector(mu, len(y))
    v = positive_rows(v, len(y))
    return 0.5 * (LOG_2PI + np.log(v) + r**2 / v)

def laplace_nll(y, mu, b):
    y = vector(y)
    r = y - vector(mu, len(y))
    b = positive_rows(b, len(y))
    return np.log(2.) + np.log(b) + np.abs(r) / b

times = np.array([0., 1., 2., 3., 14.])
center = np.full(5, times.mean())
middle = np.full(5, np.median(times))
v_hat = np.mean((times - center)**2)
b_hat = np.mean(np.abs(times - middle))
print(center[0], v_hat, middle[0], b_hat)
print(round(float(normal_nll(times, center, v_hat).mean()), 6))
print(round(float(laplace_nll(times, middle, b_hat).mean()), 6))
```

Expected output

```text
4.0 26.0 2.0 3.2
3.047987
2.856298
```

Both models score the same observations in minutes. The smaller training NLL identifies the larger fitted density product here. It cannot tell us which model will do better on future days. We will compare forecasts on separate data in the project.

<!-- page -->

### 7.5 NumPy · Score counts without a factorial product

For count $y$ and positive rate $\lambda$ per interval, the NLL is $\lambda-y\ln\lambda+\ln(y!)$. Use a log rate $t=\ln\lambda$ so the predicted rate is $e^t$. Python’s `math.lgamma(y+1)` gives the natural log of $y!$ for a nonnegative integer $y$. It avoids constructing the factorial. We use a short list of moderate counts and log rates.

```python
def count_nll(y, t):
    a = np.asarray(y)
    if a.dtype.kind not in "iu" or a.ndim != 1 or (a < 0).any():
        raise ValueError("Counts must be nonnegative integers")
    t = vector(t, len(a))
    log_fact = np.array([math.lgamma(int(k)+1) for k in a])
    with np.errstate(over="raise", invalid="raise"):
        return np.exp(t) - a*t + log_fact

counts = np.array([0, 1, 2, 5])
log_rates = np.full(4, np.log(counts.mean()))
pois = count_nll(counts, log_rates)
print(pois.round(6))
print(round(float(pois.mean()), 6))
np.testing.assert_allclose(pois[0], 2.)
```

Expected output

```text
[2.       1.306853 1.306853 3.321756]
1.983865
```

The first count is zero, yet it contributes 2 nats to the loss. Its probability under a rate of 2 is $e^{-2}$. Zero counts tell us how often a quiet interval occurs. Dropping them would change the fitted mean from $8/4=2$ to $8/3$.

For an all-zero sample the fitted rate would be zero on the closed parameter range. It has no finite log rate. The function above takes **finite** log rates and reports the loss there. A model that needs to represent zero exactly would have to handle that boundary separately.

**Numerical limits.** The routines in this chapter assume that score differences, squared residuals, rates and their sums fit in the working number format. The Gaussian and Laplace examples require strictly positive scales. Check units and values before passing in a new dataset.

<!-- page -->

### 7.6 NumPy · Differentiate a timing model

We now fit Example 6. Use $x=-1$ for quiet periods and $x=1$ for busy periods. The matrix $X$ has a leading column of ones and then the observed values of $x$. Let `theta` contain the intercept, slope and log variance, in that order. The exponentiation in the code turns that last coordinate back into $v$.

```python
x = np.repeat([-1., 1.], 4)
X = np.column_stack([np.ones(len(x)), x])
y = np.array([-3., -3., -1., -1., 1., 1., 7., 7.])

def objective(theta, X, y):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or not np.isfinite(X).all():
        raise ValueError("Expected a finite design matrix")
    theta = vector(theta, X.shape[1]+1)
    y = vector(y, len(X))
    mu = X @ theta[:-1]
    v = np.exp(theta[-1])
    J = normal_nll(y, mu, v).mean()
    r = y - mu
    grad_beta = -(X.T @ r) / (len(y) * v)
    grad_s = 0.5 * (1 - np.mean(r**2) / v)
    return J, np.append(grad_beta, grad_s)

start = np.zeros(3)
J0, g0 = objective(start, X, y)
print(round(float(J0), 6), g0)
print((start - 0.2*g0).round(6))
```

Expected output

```text
8.418939 [-1. -3. -7.]
[0.2 0.6 1.4]
```

`@` is matrix multiplication. `X.T` swaps rows and columns. `theta[:-1]` holds all entries except the last, so the variance parameter never enters the prediction of the mean. `np.append` adds its separate derivative to the end of the gradient vector.

All three components of the initial gradient are negative. The step raises the intercept and the slope and allows for more spread. The large initial variance derivative partly reflects a bad starting line. The variance will adjust again as the line improves.

<!-- page -->

### 7.7 NumPy · Test a slope before trusting the loop

A **central difference** estimates a derivative by taking two nearby function values and dividing their difference by the distance between the two inputs. Vary just one parameter at a time by $h$ in each direction. The total distance is $2h$. We check an off-center point so a zero slope cannot hide a missing factor.

```python
def finite_difference(theta, X, y, h=1e-5):
    numeric = []
    for step in h*np.eye(len(theta)):
        high = objective(theta + step, X, y)[0]
        low = objective(theta - step, X, y)[0]
        numeric.append((high-low)/(2*h))
    return np.array(numeric)

probe = np.array([0.5, 2., np.log(3.)])
_, grad = objective(probe, X, y)
check = finite_difference(probe, X, y)
np.testing.assert_allclose(grad, check, rtol=0, atol=1e-9)
print(grad.round(6))
```

Expected output

```text
[-0.166667 -0.333333 -0.541667]
```

The rows of `np.eye` have one 1 apiece. Multiplying by $h$ gives the required single-coordinate steps. With `rtol=0`, the assertion permits an absolute discrepancy of at most $10^{-9}$ in each coordinate. Too large an $h$ gives a slope over a long interval. Too small an $h$ can make the two reported losses round to the same value.

**Check the last entry independently.** At the probe, the quiet mean is $0.5-2=-1.5$ and the busy mean is $0.5+2=2.5$. The two groups have mean squared residuals $1+0.5^2=1.25$ and $9+1.5^2=11.25$. Since they have equal size, the pooled mean square is $(1.25+11.25)/2=6.25$. The log-variance derivative should therefore be

$$
\frac12\left(1-\frac{6.25}{3}\right)
=\frac{3-6.25}{6}=-\frac{13}{24}\approx-0.541667.
$$

The negative sign calls for an increase in the variance at these settings. This calculation would catch a derivative taken with respect to $v$ when the stored coordinate is actually $\ln v$.

<!-- page -->

### 7.8 NumPy · Fit both the line and its spread

Use the entire training set on every update. The learning rate of 0.2 was chosen for the scale of this small example. A **checkpoint** is a saved copy of the parameters after a particular number of updates. Keep the initial point too.

```python
def fit_np(theta0, X, y, steps=800, rate=0.2):
    theta = vector(theta0).copy()
    history = [theta.copy()]
    for _ in range(steps):
        _, g = objective(theta, X, y)
        theta -= rate*g
        history.append(theta.copy())
    return np.stack(history)

path = fit_np(start, X, y)
target = np.array([1., 3., np.log(5.)])
np.testing.assert_allclose(path[-1], target, rtol=0, atol=1e-11)
np.testing.assert_allclose(path[1], [0.2, 0.6, 1.4])
for step in [0, 1, 10, 100, 800]:
    a, w, s = path[step]
    loss, _ = objective(path[step], X, y)
    print(f"{step:3d} {a:8.5f} {w:8.5f} "
          f"{np.exp(s):8.5f} {loss:9.6f}")
```

Columns give the step, intercept, slope, variance and mean NLL.

Expected output

```text
  0  0.00000  0.00000  1.00000  8.418939
  1  0.20000  0.60000  4.05520  3.024541
 10  0.41334  1.24003  7.50096  2.489161
100  0.97478  2.92433  5.02351  2.224296
800  1.00000  3.00000  5.00000  2.223657
```

The variance passes 5 and comes back. Early on, a poor line leaves large residuals. At step 10 the variance is still responding to that earlier error. By step 800 the mean estimates have settled near $1-3=-2$ and $1+3=4$. The fitted variance is the mean squared residual around those two predictions.

`np.stack` packages the snapshots as rows. Removing the copies and saving the same mutable vector over and over would leave us with a misleading history of identical final values. The first-step check protects against this error.

<!-- page -->

### 7.9 NumPy · Turn the Huber penalty into a density

We can check both the Huber construction and the shaded area in Section 3 with one integral. Use the **midpoint rule**, which divides an interval into thin strips of equal width and uses the height at each strip’s center. For $N$ strips on $[0,\delta]$, the width is $h=\delta/N$. Strip $j$ starts at $jh$ and has midpoint $(j+1/2)h$ for $j=0,\ldots,N-1$.

```python
def huber_area(delta, strips=10000):
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("Need a positive finite threshold")
    if not isinstance(strips, int) or strips <= 0:
        raise ValueError("Need a positive integer strip count")
    h = delta / strips
    u = (np.arange(strips) + 0.5) * h
    core = 2*h*np.exp(-u**2 / 2).sum()
    tails = 2*math.exp(-delta**2 / 2) / delta
    return core, core + tails

def huber_nll(y, mu, tau, delta):
    y = vector(y)
    scale = positive_rows(tau, len(y))
    _, area = huber_area(delta)
    u = np.abs((y-vector(mu, len(y))) / scale)
    H = np.where(u <= delta, u**2/2, delta*(u-delta/2))
    return H + np.log(scale) + np.log(area)

core, area = huber_area(1.)
hn = huber_nll(times, middle, 1., 1.)
print(f"{core / np.sqrt(2*np.pi):.6f}  {area:.6f}")
print(hn.round(6))
```

Expected output

```text
0.682689  2.924310
[ 2.573059  1.573059  1.073059  1.573059 12.573059]
```

The first number divides the area of the central part by $\sqrt{2\pi}$, giving the Gaussian probability between $-1$ and $1$. The second adds the two Huber tails to the unnormalized central area. These are different ways of using the same central curve.

For the last observation, $u=(14-2)/1=12$. Its penalty is $12-1/2=11.5$. Adding $\ln Z_1$ gives the final displayed NLL. This numerical integration is intended for moderate thresholds such as 1. A very wide interval would require checking the strip width.

<!-- page -->

### 7.10 PyTorch from scratch · Check the classification losses

A **tensor** is PyTorch’s array type. We use 64-bit floating-point tensors for measured values and scores, and integer tensors for class positions. The PyTorch examples take the same checked inputs as above. PyTorch’s `logaddexp` performs the stable logarithm of a sum of two exponentials.

```python
import torch
import torch.nn.functional as F
from torch.distributions import Normal, Laplace, Poisson

def real(a):
    return torch.as_tensor(a, dtype=torch.float64)

def binary_t(z, y):
    signed = torch.where(y == 1, -z, z)
    return torch.logaddexp(torch.zeros_like(z), signed)

def class_t(a, c):
    s = a - a.max(dim=1, keepdim=True).values
    lp = s - s.exp().sum(dim=1, keepdim=True).log()
    return -lp[torch.arange(len(c), device=c.device), c]

zt, yt = real(z), real(flags)
ct = torch.as_tensor(teams, dtype=torch.long)
at = real(scores)
binary_ref = F.binary_cross_entropy_with_logits(
    zt, yt, reduction="none")
class_ref = F.cross_entropy(at, ct, reduction="none")
torch.testing.assert_close(binary_t(zt, yt), real(terms))
torch.testing.assert_close(binary_ref, real(terms))
torch.testing.assert_close(class_t(at, ct), real(ce))
torch.testing.assert_close(class_ref, real(ce))
print(round(binary_ref.mean().item(), 6),
      round(class_ref.mean().item(), 6))
```

Expected output

```text
0.562335 1.098612
```

`dim=1` is the class axis. `reduction="none"` requests separate answers for each row. That lets us detect two mistakes that would cancel in an average. `.item()` converts a scalar tensor into an ordinary Python number for printing.

Both built-in classification functions used here expect raw scores. If you have already computed log probabilities, `F.nll_loss` can instead select and negate the relevant entries for integer class labels. This is the interface used in the language example at the start of the chapter.

<!-- page -->

### 7.11 PyTorch · Check the density and count formulas

Build each formula from tensor operations. The library distributions provide an independent check. Their `log_prob` methods return log masses for discrete outcomes and log densities for continuous measurements. Negate these outputs to obtain losses.

```python
def normal_t(y, mu, v):
    return (LOG_2PI + v.log() + (y-mu).square()/v) / 2

def laplace_t(y, mu, b):
    return math.log(2.) + b.log() + (y-mu).abs()/b

def count_t(k, t):
    return t.exp() - k*t + torch.lgamma(k+1)

obs = real(times)
m, med = real(center), real(middle)
v, b = real(v_hat), real(b_hat)
k, t = real(counts), real(log_rates)
manual = [normal_t(obs, m, v), laplace_t(obs, med, b),
          count_t(k, t)]
reference = [-Normal(m, v.sqrt()).log_prob(obs),
             -Laplace(med, b).log_prob(obs),
             -Poisson(t.exp()).log_prob(k)]
numpy_rows = [normal_nll(times, center, v_hat),
              laplace_nll(times, middle, b_hat), pois]
for own, ref, rows in zip(manual, reference, numpy_rows):
    torch.testing.assert_close(own, ref)
    torch.testing.assert_close(own, real(rows))
    print(round(own.mean().item(), 6))
```

Expected output

```text
3.047987
2.856298
1.983865
```

`Normal` expects a standard deviation, so we pass the square root of the variance. `Laplace` expects its own scale $b$. `Poisson` expects the positive mean count, so we exponentiate the log rate. Giving these constructors the wrong units may still produce plausible numbers.

The first two means describe the same times. The third describes counts of messages. Its magnitude cannot tell us whether predicting counts is an easier task. We changed both the data and the type of quantity being scored.

<!-- page -->

### 7.12 PyTorch · Check the Huber normalizing constant

Let us independently check the midpoint calculation. For $\tau=\delta=1$ we can integrate from $-1$ to $1$ using **trapezoids**. On a strip of width $h$ the estimated area is $h$ times the average of its two endpoint heights. PyTorch’s `trapezoid` adds these approximate areas. We use 20,000 strips and therefore 20,001 endpoints. Then we add the two exact tail integrals from Section 5.15.

```python
grid = torch.linspace(-1., 1., 20001, dtype=torch.float64)
core_t = torch.trapezoid((-grid.square()/2).exp(), grid)
area_t = core_t + 2*math.exp(-0.5)
torch.testing.assert_close(area_t, real(area),
                           rtol=0, atol=2e-9)

u = (obs-med).abs()
penalty = torch.where(u <= 1., u.square()/2, u-0.5)
library = F.huber_loss(med, obs, delta=1., reduction="none")
torch.testing.assert_close(penalty, library)
torch.testing.assert_close(library + area_t.log(), real(hn),
                           rtol=0, atol=2e-9)
print(library.numpy())
print(round(area_t.log().item(), 6))
```

Expected output

```text
[ 1.5  0.5  0.   0.5 11.5]
1.073059
```

The library gives the penalties. The second line is the additive correction per row for this density with $\tau=1$ and $\delta=1$. The two numerical integration rules approximate the curved central region in slightly different ways. That is why the area comparison includes a small tolerance.

**Why keep the correction?** Take one fixed residual $u=2$. At $\delta=1$ the penalty is $1(2-1/2)=1.5$. At $\delta=0.1$ the penalty is $0.1(2-0.05)=0.195$. Shrinking $\delta$ further drives the unnormalized penalty toward zero. But the combined tail area $2e^{-\delta^2/2}/\delta$ grows without bound because its numerator tends to 2 and its denominator tends to zero. Adding $\ln Z_\delta$ charges for that spreading of the density.

<!-- page -->

### 7.13 PyTorch · Ask for the full Gaussian loss

The function `F.gaussian_nll_loss` has two details worth checking. It takes a variance, and its default omits the fixed $\tfrac12\ln(2\pi)$ term. The option `full=True` puts the constant back. We use variances well above the function’s small positive numerical floor.

```python
var_rows = torch.ones_like(obs) * v
short = F.gaussian_nll_loss(m, obs, var_rows,
                            reduction="none")
full = F.gaussian_nll_loss(m, obs, var_rows, full=True,
                           reduction="none")
torch.testing.assert_close(full, manual[0])
torch.testing.assert_close(full-short,
                           torch.full_like(obs, LOG_2PI/2))
print(round(short.mean().item(), 6),
      round(full.mean().item(), 6))
```

Expected output

```text
2.129048 3.047987
```

For fitting this Gaussian model the difference is harmless. If we compared the shorter answer with the complete Laplace answer from the previous page, we would reverse the ranking. Both answers must refer to the full densities in the same units.

### Check the three analytic derivatives

**Automatic differentiation** applies the chain rule through recorded tensor operations. Calling `requires_grad_()` tells PyTorch to track the parameters. The result of `torch.autograd.grad` is a tuple, so the comma after `gt` extracts its single gradient tensor.

```python
def objective_t(theta, X, y):
    mu = X @ theta[:-1]
    return normal_t(y, mu, theta[-1].exp()).mean()

Xt, Yt = real(X), real(y)
trial = real(probe).clone().requires_grad_()
gt, = torch.autograd.grad(objective_t(trial, Xt, Yt), trial)
torch.testing.assert_close(gt, real(grad))
print(gt.numpy().round(6))
```

Expected output

```text
[-0.166667 -0.333333 -0.541667]
```

The finite difference, the hand derivative and PyTorch now agree at the same test point. A final check will compare all the updates.

<!-- page -->

### 7.14 PyTorch · Follow every update

The loop below uses the likelihood we wrote by hand. Calling `backward()` accumulates derivatives in the parameter tensor’s `grad` field. We clear that field before computing the next gradient. `no_grad()` prevents the parameter update itself from becoming part of the next derivative calculation.

```python
def fit_t(theta0, X, y, steps=800, rate=0.2):
    X, y = real(X), real(y)
    theta = real(theta0).clone().requires_grad_()
    history = [theta.detach().clone()]
    for _ in range(steps):
        theta.grad = None
        loss = objective_t(theta, X, y)
        loss.backward()
        with torch.no_grad():
            theta -= rate*theta.grad
            history.append(theta.clone())
    return torch.stack(history).numpy()

path_t = fit_t(start, X, y)
np.testing.assert_allclose(path_t, path, rtol=0, atol=1e-11)
np.testing.assert_allclose(start, np.zeros(3))
print(path_t.shape)
print(path_t[-1].round(6))
print(round(float(np.exp(path_t[-1, -1])), 6))
```

Expected output

```text
(801, 3)
[1.       3.       1.609438]
5.0
```

`detach()` removes the link to the recorded computation. `clone()` makes a separate copy, which matters because `torch.as_tensor` can share storage with a NumPy input. Our check on `start` verifies that fitting left the starting array alone.

The third fitted parameter is about 1.609438. Reporting this number as a time uncertainty would mix up three different quantities.

| Object | Value | Interpretation |
|:--|--:|:--|
| $s$ | $\ln5$ | Log of the numerical variance in our chosen units |
| $v=e^s$ | $5$ | Variance in squared minutes |
| $\sigma=\sqrt v$ | $\sqrt5\approx2.236$ | Standard deviation in minutes |

The common standard deviation describes spread around the fitted line. We still have to decide whether a single number describes both quiet and busy periods well.

<!-- page -->

## 8. Common mistakes

### Scoring the wrong observation

**Reading likelihood backward.** A record can be twice as likely under setting A as under B. That ratio alone does not mean that A is twice as probable given the record. State what was held fixed and what was varied. If you want to say how certain a fitted parameter is, you need additional statistical reasoning.

**Multiplying rows without checking how they were collected.** A message and a copy of that message in an audit log may look like two successes. Once we know the first record, the matching copy is guaranteed. Its conditional probability is one and its additional log contribution is zero. Trace the origin of a row before treating it as fresh evidence.

**Dropping the order from a sequence.** Three escalations in four trials can have four different orders. For the common chance model they all have the same probability. In a sequence where one outcome changes the next, the orders can have very different probabilities. Exercise 9 gives a pair of records with identical counts and a sixteenfold difference in likelihood.

**Treating an unfinished job as finished.** A customer still waiting after four minutes has a waiting time greater than four. The observation contributes the probability of exceeding four minutes. Putting a four in the completion-time column would invent a finishing event. Exercise 10 works through the distinction.

### Losing information inside the computer

**Multiplying first and taking the log afterward.** Floating-point arithmetic stores a finite set of values. A positive product can be so small that it rounds to zero, an effect called **underflow**. Compute each log contribution first. For classification use log probabilities computed from scores when possible.

**Negating twice.** A library distribution’s `log_prob` returns the log of the modeled mass or density. To minimize a loss, negate it once. A function that already returns NLL needs no second sign change. Test a label that the model gives probability $1/2$. Its NLL should be $+\ln 2$.

**Taking a log of the mean probability.** Two observed labels with probabilities $1/4$ and $3/4$ have mean NLL

$$
-\tfrac12[\ln(1/4)+\ln(3/4)]=-\tfrac12\ln(3/16)\approx0.8370.
$$

Taking the negative log of the average instead gives $-\ln(1/2)\approx0.6931$. Averaging before the log has changed the objective.

<!-- page -->

### Treating all spread parameters as interchangeable

**Supplying the wrong units.** A Gaussian standard deviation of 3 minutes means variance 9 squared minutes. A Laplace scale of 3 minutes enters an absolute-error term as a divisor of 3. A log variance of 3 means a numerical variance of $e^3$. Write the units next to each value before choosing a software function.

**Removing a term because it was fixed in an earlier model.** When fitting only a line at a known common variance, dropping the Gaussian normalization is safe. When fitting the variance too, the normalization contains $\ln v$. Removing it rewards ever larger variances regardless of the line. For a comparison against a different density family, restore all constants as well.

**Calling a negative density loss a bug.** If a time is uniform over half a minute, the density is 2 per minute inside its window and the NLL is $-\ln2$. Test that the area is one. A negative discrete NLL would imply an impossible mass above one.

### Accepting a numerical result without checking the model

**Equating a vanishing training error with a well-determined spread.** With a perfect fit the common Gaussian variance can collapse toward zero. Inspect fitted variances and tiny residuals together. If the instrument only reports rounded readings, use a model of those recorded intervals.

**Assuming a best setting exists and is unique.** A finite logit cannot represent a probability of exactly one. Two duplicated features can let different weight vectors give the same predictions. Ask separately whether the best value is attainable and whether the fitted parameters are determined by the observations.

**Comparing totals across unequal samples.** A model scoring 100 observations can have a much larger total NLL than one scoring 10 even when their average costs match. Use the same cases for a paired comparison. Report the sample size and the averaging unit. In a language model, weighting every word equally gives long messages more influence than first averaging within each message.

**Selecting a model on its own training data.** Adding adjustable parameters can improve the fit to noise. Fit on the training records, compare alternatives on separate validation records and evaluate the chosen procedure on untouched test records. The next project makes that distinction visible in eight observations per split.

<!-- page -->

## 9. Ten exercises

Use natural logarithms. Write $L$ for the likelihood, $\ell=\ln L$ for its logarithm and $J=-\ell/n$ for the mean negative log likelihood of $n$ observations. The [full solutions](#solutions-to-the-ten-exercises) follow the mini project.

### Easy · Identify the observation

**1. A sequence and a tally.** A repair shop records 1 for a successful repair and 0 for a failure. Five independent attempts have the same success probability $p$. One notebook records $[1,0,0,1,0]$. A second notebook records only “two successes in five attempts” for the same work.

Write the likelihood for each record and evaluate both at $p=0.4$. Show that the same $p$ maximizes both. Should a modeler multiply these two likelihoods together upon receiving both notebooks? Explain.

**2. Two zeros on screen.** Two classifiers score 2,000 independent labels. On each example A gives the observed label probability $1/2$ and B gives it $3/5$. A computer rounds positive values below $2^{-1075}$ to zero when storing them in its 64-bit format.

Find each model’s $\ell$ and $J$. Use logarithms to check what happens if you round each exact product to this format. Which model has the greater likelihood? By how many nats does its log likelihood exceed the other?

**3. A fast sensor.** A sensor’s delay is uniform between 0 and $0.25$ seconds. This means the probability density has a constant height on that interval and is zero outside it. The total area under the density is one.

Find the height. What is the probability of exactly $0.09$ seconds? What is the probability of a delay between $0.08$ and $0.10$ seconds? Repeat in milliseconds, using 1,000 milliseconds per second. Find the change in log density at the same physical delay. Could a continuous observation have a negative value of $J$?

### Medium · Fit a model and check the assumptions

**4. A class with no examples.** A factory reports only a tally from six independent inspections with the same class probabilities. It lists five passes, one repair and zero discards. Use this class order. Find the probability vector that maximizes the likelihood, allowing zeros. Start by giving discards probability $a$ and passes a fraction $u$ of the remaining probability. Can a softmax model attain this fit with finite scores? Give scores that approach it.

**5. A long pause.** Five independent scans take $3,4,4,5,24$ seconds. Fit one Laplace distribution with center $\mu$ and scale $b>0$. Show why pairing the shortest and longest times helps locate $\mu$. Derive the fitted $b$. For comparison, find the fitted mean of a Gaussian with fixed positive variance. Repeat both fits after replacing 24 with 104. Which estimates move?

<!-- page -->

### Medium continued · What counts as evidence?

**6. Unequal observation times.** Each robot is watched for a fixed number of hours, its **exposure**. Assume independent Poisson counts. Robot $i$ records $y_i$ faults over $t_i$ hours and has expected count $\lambda t_i$, where $\lambda>0$ is the common rate per hour.

| Robot | Hours $t_i$ | Faults $y_i$ |
|:--|--:|--:|
| A | 1 | 2 |
| B | 2 | 0 |
| C | 5 | 10 |

Derive the rate estimate. Compare it with the simple average of the three observed rates. Which weighting of those rates gives the likelihood estimate? Quantify the log likelihood advantage of that estimate.

**7. A duplicated reading.** Two scales give independent Gaussian readings of 8 and 12 grams with known variances 1 and 4 in squared grams. Estimate their common mean $\mu$. A spreadsheet duplicates the 12. What estimate results if the copy is treated as an independent reading of variance 4? Give the correct likelihood contribution of a guaranteed copy.

### Hard · Test the limits of a likelihood

**8. Two weights, one signal.** A regression model uses one feature twice, giving $\mu_i=w_1 x_i+w_2 x_i$. Assume independent Gaussian outcomes with those means and a shared unknown variance $v>0$.

Start with $(x_1,y_1)=(1,3)$ and $(x_2,y_2)=(2,6)$. Find every pair of weights that fits both observations exactly. Does a maximum likelihood estimate of the full model exist? Now change only $y_2$ to 7. Find all maximizing triples $(w_1,w_2,v)$. Could more observations using the same duplicated feature distinguish the two weights?

**9. Predict the next bit.** A device starts each run with a bit, 0 or 1, each equally likely. At every later step, given the entire history, it repeats the previous bit with probability $p$ and flips it with probability $1-p$. The two runs below are independent.

| Run | Bits in time order |
|:--|:--|
| A | 0 0 1 1 1 0 |
| B | 0 1 0 1 1 0 |

Compare the two string probabilities at $p=0.8$. Could a model with independent bits and a common chance of a 1 distinguish them by likelihood? Fit one shared repeat probability to the two runs. What estimate would you obtain if you joined the strings and forgot the restart?

**10. Still running after four minutes.** Four independent jobs start together. Each completion time $Y$ has an exponential distribution with density $f(t)=\lambda e^{-\lambda t}$ for $t\ge0$ and zero elsewhere, with rate $\lambda>0$ per minute. Two jobs finish at 1 and 3 minutes. Observation stops as planned at minute 4 while the other two jobs are still running. Each job’s identity is recorded.

Find the probability of lasting beyond any time $t\ge0$. Use the two exact times and both incomplete records to fit $\lambda$. Compare with dropping the unfinished jobs or recording both as completed at minute 4. Derive a rule for any number of jobs with fixed observation deadlines. What happens if no job finishes?

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**Fix the observed data.** A likelihood $L(\theta)$ evaluates their joint mass or density as a function of parameters $\theta$. The maximum likelihood estimate gives the largest attainable value. Several settings can tie, and a best finite setting may be absent.

**Build the right product.** For independent labels $y_i$ given inputs $x_i$, multiply the corresponding conditional masses or densities $f_\theta(y_i\mid x_i)$. For a sequence, use the conditional probability of each value given its history. Use interval probabilities when intervals are what you observed.

$$
L(\theta)=\prod_{i=1}^n f_\theta(y_i\mid x_i),\qquad
\ell(\theta)=\ln L(\theta),\qquad
J(\theta)=-\frac1n\sum_i\ln f_\theta(y_i\mid x_i).
$$

Maximizing $L$ or $\ell$ minimizes the mean NLL $J$. Sum log terms directly. Let $r=y-\mu$ be a measurement minus its predicted center. For one row the model determines the cost.

| Outcome model | Negative log mass or density |
|:--|:--|
| Bernoulli flag, chance $p$ of 1 | $-y\ln p-(1-y)\ln(1-p)$ |
| Categorical, recorded index $c$ | $-\ln p_c$ |
| Gaussian, variance $v>0$ | $\tfrac12[\ln(2\pi v)+r^2/v]$ |
| Laplace, scale $b>0$ | $\ln(2b)+\lvert r\rvert/b$ |
| Poisson, mean count $\lambda>0$ | $\lambda-y\ln\lambda+\ln(y!)$ |

**Fit.** With a fixed common spread, the Gaussian leads to mean squared error and the Laplace to mean absolute error. For a constant center, their fits are the sample mean and a sample median respectively. With positive residual variation the best shared Gaussian variance is the mean square of the residuals. The best Laplace scale is their mean absolute value.

**Huber connection.** Exponentiating the negative Huber penalty and dividing by its total area gives a density. If you change the threshold, recompute that area.

**Compare.** Retain every parameter-dependent term. Use the same outcomes and units, complete density formulas and a common evaluation set. A density may exceed one. A probability cannot.

> **Desk answer.** A reply-time model can predict a spread as well as a center. Two systems with identical centers have the same squared errors. The one that assigns larger joint density to the held-out measurements earns a smaller mean NLL.

<!-- page -->

### Mini project · How wide should each queue’s forecast be?

The desk displays a predicted reply time and an estimate of typical variation around it. It will keep the same line in every candidate. Your job is to decide how much to trust the apparent difference between the quiet and busy queues.

Continue the notebook from Section 7. This project uses 24 synthetic messages in three sets of eight. Each set has four quiet messages followed by four busy messages. Every row is a distinct observation. We treat the signed times as continuous measurements in minutes. No additional data or packages are needed.

| Split | Role | Quantity chosen |
|:--|:--|:--|
| Training | Estimate the line and spread | Means and variance estimates |
| Validation | Compare three rules for spread | One mixing weight |
| Test | Evaluate the frozen choice | Nothing further |

**Step 1. Recover the training estimates.** From Example 6, the quiet and busy mean offsets are $-2$ and $4$. Their separate residual mean squares are 1 and 9. The shared estimate is $(4\cdot1+4\cdot9)/8=5$. **Pooling** means using evidence from both queues to estimate a common quantity. The shared variance is fully pooled.

Define a mixing weight $\alpha$ (alpha) between 0 and 1. For each queue $g$, let $v_g$ be its fitted variance and $v_{\rm pool}$ the common fitted variance. Form

$$
v_g(\alpha)=(1-\alpha)v_{\rm pool}+\alpha v_g.
$$

This is a weighted average of variances. We take the square root only after making the choice. At $\alpha=1/2$ the two results are $(5+1)/2=3$ and $(5+9)/2=7$.

| $\alpha$ | How much to share | Quiet variance | Busy variance |
|--:|:--|--:|--:|
| 0 | Use the same value for both | 5 | 5 |
| $1/2$ | Move halfway to each separate estimate | 3 | 7 |
| 1 | Use each queue’s estimate alone | 1 | 9 |

**Decide the rule now.** Pick the smallest validation mean Gaussian NLL. In a tie use the smaller $\alpha$. Then compare that selection with the shared baseline on test data. Report both the change in mean NLL and any change in RMSE. The halfway option is a candidate we chose to test. The likelihood calculation did not force that choice.

<!-- page -->

### Mini project · Reproduce the training numbers

**Step 2. Use training data only.** Each observation has queue code $-1$ or $1$. For this balanced exercise, `reshape(2, 4)` lays the first four residual squares in one row and the next four in another. Taking the mean along axis 1 gives one estimate per queue.

```python
beta = path[-1, :-1].copy()
means = X @ beta
train_sq = (y - means)**2
pooled = train_sq.mean()
separate = train_sq.reshape(2, 4).mean(axis=1)
alpha_grid = np.array([0., 0.5, 1.])

def variances(alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("Weight outside [0, 1]")
    pair = (1-alpha)*pooled + alpha*separate
    return np.repeat(pair, 4)

def report(observed, alpha):
    costs = normal_nll(observed, means, variances(alpha))
    by_queue = costs.reshape(2, 4).mean(axis=1)
    return costs.mean(), by_queue

np.testing.assert_allclose(means, np.repeat([-2., 4.], 4))
np.testing.assert_allclose(separate, [1., 9.])
np.testing.assert_allclose(pooled, 5.)
for alpha in alpha_grid:
    score, _ = report(y, alpha)
    print(f"{alpha:.1f}  {score:.6f}")
```

Expected output

```text
0.0  2.223657
0.5  2.084831
1.0  1.968245
```

Training favors the separate estimates. Given a fixed line, each group gets to minimize its own cost. The shared estimate forces the same value onto both. For the separate estimates, substituting $M_g=v_g$ in each group gives the average

$$
\frac14[\ln(2\pi\cdot1)+1+\ln(2\pi\cdot9)+1]\approx1.968245.
$$

With four observations per group, the separate numbers can be sensitive to the particular messages sampled. We will check the selection on different messages. The fixed ordering is a convenience for this notebook. In a shuffled table use the actual queue code to group observations.

<!-- page -->

### Mini project · Choose a rule on validation data

**Step 3. Keep the predictions fixed.** The next eight replies give the following offsets. Calculate signed residuals by subtracting the *training* means.

| Queue | Validation offsets | Residuals | Mean square |
|:--|:--|:--|--:|
| Quiet | $-4,-3,-1,0$ | $-2,-1,1,2$ | $10/4=2.5$ |
| Busy | $0,3,5,8$ | $-4,-1,1,4$ | $34/4=8.5$ |

Let $M_g$ be the observed mean squared residual for queue $g$ on the split being scored. At proposed variance $v$ that group contributes mean cost

$$
J_g(v)=\tfrac12[\ln(2\pi v)+M_g/v].
$$

For the halfway rule, use $v=3$ for quiet and $v=7$ for busy.

$$
\begin{aligned}
J_{\rm quiet}(3)&=\tfrac12[\ln(6\pi)+2.5/3]\approx1.884911,\\
J_{\rm busy}(7)&=\tfrac12[\ln(14\pi)+8.5/7]\approx2.499036.
\end{aligned}
$$

Each group has four rows. Weighting both equally gives a mean of approximately $2.191974$ using unrounded values. Compare this with both alternatives.

```python
valid = np.array([-4., -3., -1., 0., 0., 3., 5., 8.])
val_scores = []
for alpha in alpha_grid:
    score, group = report(valid, alpha)
    val_scores.append(score)
    print(f"{alpha:.1f}  {group[0]:.6f}  "
          f"{group[1]:.6f}  {score:.6f}")
chosen = alpha_grid[np.argmin(val_scores)]
assert chosen == 0.5
```

Columns give the weight, quiet NLL, busy NLL and overall NLL.

Expected output

```text
0.0  1.973657  2.573657  2.273657
0.5  1.884911  2.499036  2.191974
1.0  2.168939  2.489773  2.329356
```

`np.argmin` returns the first position with the smallest value. Because the weights are sorted, that implements our tie rule. We lock the halfway choice. The training winner lost mainly because its quiet variance of 1 was too small for the new quiet observations.

<!-- page -->

### Mini project · Score the unopened test set

**Step 4. Evaluate the selected rule and the baseline.** Read this last set only after recording the validation choice. We make no further changes.

| Queue | Test offsets | Residuals | Mean square |
|:--|:--|:--|--:|
| Quiet | $-4,-2,-2,0$ | $-2,0,0,2$ | $8/4=2$ |
| Busy | $0,2,6,8$ | $-4,-2,2,4$ | $40/4=10$ |

The mean square is $(8+40)/8=6$ for both rules. They also have identical absolute errors, summing to $2+0+0+2+4+2+2+4=16$ minutes. Their MAE is $16/8=2$ minutes.

The common variance of 5 gives $\tfrac12[\ln(10\pi)+6/5]\approx2.323657$. For the selected rule, average the two queue losses.

$$
J_{\rm selected}=\frac14\left[\ln(6\pi)+\frac23+\ln(14\pi)+\frac{10}7\right]
\approx2.203879.
$$

```python
test = np.array([-4., -2., -2., 0., 0., 2., 6., 8.])
base, base_by = report(test, 0.)
selected, sel_by = report(test, chosen)
rmse = np.sqrt(np.mean((test-means)**2))
mae = np.mean(np.abs(test-means))
print("shared  ", base_by.round(6), round(float(base), 6))
print("selected", sel_by.round(6), round(float(selected), 6))
print(f"NLL decrease {base-selected:.6f}")
print(f"RMSE {rmse:.6f}  MAE {mae:.6f}")
np.testing.assert_allclose(rmse, np.sqrt(6.))
np.testing.assert_allclose(mae, 2.)
```

Expected output

```text
shared   [1.923657 2.723657] 2.323657
selected [1.801578 2.606179] 2.203879
NLL decrease 0.119779
RMSE 2.449490  MAE 2.000000
```

The decrease is computed before rounding. Subtracting the displayed losses instead can change the last digit. The new rule scores better for both queues in this test set. It gives no improvement at all to the estimated reply times themselves.

<!-- page -->

### Mini project · Deliver a forecast the desk can interpret

**Step 5. Translate back to minutes.** The fitted centers were offsets, so add 30. The fitted spreads were variances, so take square roots.

| Quantity | Quiet | Busy |
|:--|--:|--:|
| Predicted response time | $30-2=28$ min | $30+4=34$ min |
| Selected variance | $3$ squared min | $7$ squared min |
| Predicted standard deviation | $\sqrt3\approx1.73$ min | $\sqrt7\approx2.65$ min |

How should we describe that spread? For a Gaussian with mean $\mu$ and standard deviation $\sigma$, the interval from $\mu-\sigma$ to $\mu+\sigma$ contains about 68.3 percent of the model’s probability. To see the connection with the shaded curve in Section 3, change coordinates to $u=(y-\mu)/\sigma$. Then $y=\mu+\sigma u$ and $dy=\sigma\,du$. The endpoints become $-1$ and $1$. Substituting in the density integral cancels the factor $\sigma$.

$$
\begin{aligned}
\int_{\mu-\sigma}^{\mu+\sigma}
\frac{e^{-(y-\mu)^2/(2\sigma^2)}}{\sigma\sqrt{2\pi}}\,dy
&=\int_{-1}^1\frac{e^{-u^2/2}}{\sigma\sqrt{2\pi}}\sigma\,du\\
&=\int_{-1}^1\frac{e^{-u^2/2}}{\sqrt{2\pi}}\,du\approx0.683.
\end{aligned}
$$

Our selected rule covers the two zero residuals among the quiet observations. It also covers $-2$ and 2 among the busy observations. That is $4/8=50$ percent of this test set. A small sample can differ considerably from the model’s probability. The calculation gives us a concrete check to repeat on more shifts.

### A note to the support desk

> Keep the estimates of 28 minutes when quiet and 34 minutes when busy. The test data favored allowing more variation when busy, with estimated standard deviations of 1.73 and 2.65 minutes respectively. The typical size of our point prediction errors stayed the same. Only four of eight observed replies fell within one predicted standard deviation, so I would collect more shifts before advertising a time window to customers.

**Your deliverable.** Save the three validation scores, both test results, the unit conversions and your own recommendation. Include one limitation. For example, the Gaussian model for signed offsets allows values below $-30$ minutes, which imply impossible negative waiting times. The fitted centers here are many standard deviations away from that boundary. Check the assumption again if you apply the model to much shorter waits.

<!-- page -->

## Solutions to the ten exercises

### 1. A sequence and a tally

Each 1 contributes $p$ and each 0 contributes $1-p$. Independence gives the ordered record probability

$$
L_{\rm order}(p)=p(1-p)(1-p)p(1-p)=p^2(1-p)^3.
$$

Choose one success position in five ways and the other in four. Swapping their names counts each pair twice. The tally covers $5\times4/2=10$ mutually exclusive sequences, each with this same probability. Thus $L_{\rm tally}=10L_{\rm order}$. At $p=0.4$ the two values are $0.4^2(0.6)^3=0.16(0.216)=0.03456$ and $10(0.03456)=0.3456$.

Multiplying by ten preserves the maximizing $p$. For $0<p<1$,

$$
\begin{aligned}
\ell_{\rm order}(p)&=2\ln p+3\ln(1-p),\\
\ell'_{\rm order}(p)&=\frac2p-\frac3{1-p}
=\frac{2(1-p)-3p}{p(1-p)}=\frac{2-5p}{p(1-p)}.
\end{aligned}
$$

The denominator is positive. The derivative changes from positive to negative at $p=2/5$. Both endpoints give zero likelihood. Thus $2/5$ maximizes both records’ likelihoods. Given the sequence, the matching tally has probability one. Their joint likelihood is $L_{\rm order}\times1$. Multiplying the two original likelihoods would count the same evidence twice.

### 2. Two zeros on screen

For a common probability $q$ assigned to each observed label, $L=q^{2000}$, $\ell=2000\ln q$ and $J=-2000\ln(q)/2000=-\ln q$.

| Model | Log likelihood $\ell$ | Mean loss $J$ |
|:--|--:|--:|
| A | $-2000\ln2\approx-1386.294361$ | $\ln2\approx0.693147$ |
| B | $2000\ln(3/5)\approx-1021.651248$ | $\ln(5/3)\approx0.510826$ |

Both log likelihoods are below $\ln(2^{-1075})=-1075\ln2\approx-745.133219$. The logarithm preserves order, so both exact products lie below the rounding threshold. Storing them gives two zeros. The log likelihood advantage of B is

$$
\ell_B-\ell_A=2000\ln\frac{3/5}{1/2}
=2000\ln(6/5)\approx364.643114\text{ nats}.
$$

Use the original probabilities to sum logs. Taking logs of the stored zeros would be too late.

<!-- page -->

### 3. A fast sensor

**Work in seconds.** Let $h$ be the density height. The area of a rectangle is its width times its height. The full rectangle has width $0.25-0=0.25$ seconds, so

$$
0.25h=1,\qquad h=1/0.25=4\text{ per second}.
$$

An individual point has width zero, giving probability zero even where the density is 4. Let $Y$ denote the delay in seconds. For the requested interval the area is

$$
\Pr(0.08\le Y\le0.10)=(0.10-0.08)4=0.02(4)=0.08.
$$

**Change the units.** Let $U=1000Y$ denote the same delay in milliseconds. The full interval is now $[0,250]$. Its height must be $1/250=0.004$ per millisecond so the total area stays at one. Exactly 90 milliseconds still has zero probability. The interval endpoints are $1000(0.08)=80$ and $1000(0.10)=100$. Hence

$$
\Pr(80\le U\le100)=(100-80)(0.004)=20(0.004)=0.08.
$$

Making the width 1,000 times larger divided the height by 1,000. Write $f_Y$ and $f_U$ for the two densities. At the stated delay the log density changes by

$$
\begin{aligned}
\ln f_U(90)-\ln f_Y(0.09)
&=\ln(0.004)-\ln4\\
&=\ln(0.004/4)=\ln(1/1000)\\
&=-\ln1000\approx-6.907755.
\end{aligned}
$$

With one observation, $J=-\ln f$ at the recorded value. In seconds this gives $-\ln4\approx-1.386294$. In milliseconds it gives $-\ln(0.004)\approx5.521461$. A density above one can give a negative loss. The sign changed even though both descriptions predict the same chance for every corresponding interval.

**Which number belongs in the likelihood?** A report that gives only the interval contributes its probability $0.08$. A model for the exact continuous measurement uses its density in the chosen units. Record the observation format alongside the units when comparing models.

<!-- page -->

### 4. A class with no examples

The class probabilities for pass, repair and discard are

$$
[(1-a)u,\ (1-a)(1-u),\ a],\qquad 0\le a,u\le1.
$$

Giving discards probability $a$ leaves $1-a$ to split between passes and repairs. With counts alone there are six possible positions for the one repair. Each ordering has five pass factors and one repair factor. There is no observed discard to contribute a factor. Thus

$$
\begin{aligned}
L(a,u)&=6[(1-a)u]^5[(1-a)(1-u)]\\
&=6(1-a)^6u^5(1-u).
\end{aligned}
$$

For $0<u<1$ the factor $u^5(1-u)$ is positive. The factor $(1-a)^6$ is largest at $a=0$. The endpoints $u=0,1$ assign zero probability to at least one observed class. Set $a=0$ and optimize the remaining log likelihood.

$$
\begin{aligned}
\ell(0,u)&=\ln6+5\ln u+\ln(1-u),\\
\frac{\partial\ell}{\partial u}
&=\frac5u-\frac1{1-u}
=\frac{5(1-u)-u}{u(1-u)}\\
&=\frac{5-6u}{u(1-u)}.
\end{aligned}
$$

The denominator is positive throughout the interior. The numerator changes from positive to negative at $u=5/6$. Substitution gives the unique maximizing vector

$$
[(1-0)5/6,\ (1-0)(1-5/6),\ 0]=[5/6,1/6,0].
$$

**What softmax can express.** Every finite score has a positive exponential. Dividing by their sum keeps each class probability positive. Take the scores $[\ln5,0,-t]$ for increasing $t>0$. Their exponentials sum to $5+1+e^{-t}=6+e^{-t}$, giving

$$
p(t)=\frac{[5,1,e^{-t}]}{6+e^{-t}}.
$$

As $t$ grows, $e^{-t}$ approaches zero. The first two shares approach $5/6$ and $1/6$ and the last approaches zero. No finite $t$ attains the optimum. A sample of six with zero discards still leaves open the possibility of a discard on the next inspection.

<!-- page -->

### 5. A long pause

For a scan of duration $y_i$, the Laplace density is $e^{-|y_i-\mu|/b}/(2b)$. Write $S(\mu)=\sum_{i=1}^5|y_i-\mu|$. Multiplying the five densities, then taking the logarithm, gives

$$
L(\mu,b)=(2b)^{-5}e^{-S(\mu)/b},\qquad
\ell(\mu,b)=-5\ln(2b)-S(\mu)/b.
$$

For every positive $b$, a smaller $S$ gives a larger $\ell$. Write $M$ for the longest time, either 24 or 104. Pair the extremes and then the next two extremes, leaving one 4.

$$
S(\mu)=(|3-\mu|+|M-\mu|)+(|4-\mu|+|5-\mu|)+|4-\mu|.
$$

On a line, traveling from 3 through $\mu$ to $M$ covers at least $M-3$. The distance equals $M-3$ whenever $3\le\mu\le M$. The second pair costs at least $5-4=1$, attained for $4\le\mu\le5$. The last term costs at least zero, attained only at $\mu=4$. All three bounds hold with equality there, so the unique fitted center is 4.

At this center the absolute errors are $1,0,0,1,M-4$, giving $S(4)=1+0+0+1+M-4=M-2$. Differentiate with respect to $b$, using the derivative $-1/b^2$ of $1/b$.

$$
\begin{aligned}
\frac{\partial\ell}{\partial b}
&=-5\frac{2}{2b}+\frac{S(4)}{b^2}
=\frac{S(4)-5b}{b^2}.
\end{aligned}
$$

The derivative is positive below $b=S(4)/5$ and negative above it. This gives the joint fit because the same center was best at every possible scale.

**Check the Gaussian fit.** With fixed variance $v$, only the squared residuals depend on the mean. The chain rule gives

$$
\begin{aligned}
\frac{\partial\ell}{\partial\mu}
&=-\frac{1}{2v}\sum_{i=1}^5 2(y_i-\mu)(-1)
=\frac{\sum_i y_i-5\mu}{v}\\
&=\frac{3+4+4+5+M-5\mu}{v}=\frac{16+M-5\mu}{v}.
\end{aligned}
$$

Its sign changes from positive to negative at $\mu=(16+M)/5$.

| Longest scan | Laplace center | Laplace scale | Gaussian mean |
|--:|--:|--:|--:|
| 24 | 4 | $(24-2)/5=4.4$ | $(16+24)/5=8$ |
| 104 | 4 | $(104-2)/5=20.4$ | $(16+104)/5=24$ |

The Laplace center stays fixed. The fitted scale and the Gaussian mean each rise by $80/5=16$ seconds. A stable center can coexist with a large change in estimated spread.

<!-- page -->

### 6. Unequal observation times

A Poisson count $y_i$ with mean $\lambda t_i$ has probability $e^{-\lambda t_i}(\lambda t_i)^{y_i}/y_i!$. The factorial $y_i!$ multiplies the positive integers up to $y_i$, with $0!=1$. Independence gives

$$
\begin{aligned}
L(\lambda)&=\prod_{i=1}^3\frac{e^{-\lambda t_i}(\lambda t_i)^{y_i}}{y_i!},\\
\ell(\lambda)&=\sum_{i=1}^3[-\lambda t_i+y_i\ln\lambda+y_i\ln t_i-\ln(y_i!)].
\end{aligned}
$$

Let $C=\sum_i[y_i\ln t_i-\ln(y_i!)]$. It contains no $\lambda$. The totals are $1+2+5=8$ hours and $2+0+10=12$ faults. Thus

$$
\ell(\lambda)=-8\lambda+12\ln\lambda+C,\qquad
\ell'(\lambda)=-8+\frac{12}{\lambda}=\frac{12-8\lambda}{\lambda}.
$$

The derivative is positive until $12=8\lambda$ and negative afterward. The maximizing rate is $\hat\lambda=12/8=3/2$ faults per hour. Even the robot with zero faults contributes its two hours to the denominator.

**Which average?** The individual rates are $2/1=2$, $0/2=0$ and $10/5=2$. Their simple average is $(2+0+2)/3=4/3$. Weighting by each robot’s share of the total time gives

$$
\begin{aligned}
\sum_{i=1}^3\frac{t_i}{8}\frac{y_i}{t_i}
&=\frac18(2)+\frac28(0)+\frac58(2)\\
&=\frac{2+0+10}{8}=\frac32.
\end{aligned}
$$

Each hour gets equal weight. Check the gain in log likelihood by subtracting the two values. The identical terms $C$ cancel.

$$
\begin{aligned}
\ell(3/2)-\ell(4/3)
&=12[\ln(3/2)-\ln(4/3)]-8(3/2-4/3)\\
&=12\ln(9/8)-8(9/6-8/6)\\
&=12\ln(9/8)-4/3\approx0.080063\text{ nats}.
\end{aligned}
$$

This positive difference checks the ordering. It measures how well the rates explain this record under the assumed common rate.

<!-- page -->

### 7. A duplicated reading

**Use each observation once.** For a Gaussian reading $y_i$ with known variance $v_i$, the log density is $-\ln(2\pi v_i)/2-(y_i-\mu)^2/(2v_i)$. Collect the terms independent of $\mu$ in $C$. Adding the two log densities gives

$$
\ell(\mu)=C-\frac{(8-\mu)^2}{2(1)}-\frac{(12-\mu)^2}{2(4)}.
$$

Each squared residual contributes $-2(y_i-\mu)(-1)/(2v_i)=(y_i-\mu)/v_i$ to the derivative. Therefore

$$
\begin{aligned}
\ell'(\mu)&=8-\mu+\frac{12-\mu}{4}
=\frac{32-4\mu+12-\mu}{4}=\frac{44-5\mu}{4},\\
0&=44-5\hat\mu,\qquad \hat\mu=44/5=8.8\text{ grams}.
\end{aligned}
$$

The derivative changes from positive to negative there. The scale with variance 1 gets four times the weight of the scale with variance 4. The fitted mean lies closer to 8.

**Count the copy as independent.** The erroneous model adds the second reading’s log density again. The resulting derivative is

$$
8-\mu+2\frac{12-\mu}{4}
=\frac{32-4\mu+24-2\mu}{4}=\frac{56-6\mu}{4}.
$$

It changes from positive to negative at $\mu=56/6=28/3\approx9.333333$ grams. Duplicating a row in a file has moved the estimate.

**Use the recording process.** Denote the two original readings by $Y_1,Y_2$ and the copied cell by $D$. The spreadsheet rule sets $D=Y_2$. Given the originals, the matching copy has probability one. A mismatched copy has probability zero. If $f_1$ and $f_2$ denote the original densities, the joint likelihood for the observed record is

$$
L(\mu)=f_1(8\mid\mu)f_2(12\mid\mu)\times1.
$$

The matching copy adds $\ln1=0$ to the log likelihood, preserving the 8.8 gram estimate. The crucial detail is the known copying rule. Two independently collected readings can also agree after rounding.

<!-- page -->

### 8. Two weights, one signal

Write $s=w_1+w_2$. Then $\mu_i=sx_i$. Define $R(s)=\sum_{i=1}^2(y_i-sx_i)^2$, the sum of squared residuals. Each Gaussian density contributes a factor $1/\sqrt{2\pi v}$. Multiplying the two factors and adding the exponents gives

$$
L(s,v)=\frac1{2\pi v}e^{-R(s)/(2v)},\qquad
\ell(s,v)=-\ln(2\pi v)-\frac{R(s)}{2v}.
$$

**Exact fit.** With outcomes 3 and 6,

$$
R(s)=(3-s)^2+(6-2s)^2=(3-s)^2+4(3-s)^2=5(3-s)^2.
$$

This vanishes exactly at $s=3$. Every pair $(a,3-a)$ with real $a$ gives that sum. For any such pair $L=1/(2\pi v)$. Halving $v$ doubles the likelihood and we can keep halving. There is no maximum for positive $v$.

**Change the second observation.** For every fixed $v>0$, maximizing $\ell$ requires the smallest $R$. Expand and complete the square.

$$
\begin{aligned}
R(s)&=(3-s)^2+(7-2s)^2\\
&=9-6s+s^2+49-28s+4s^2=5s^2-34s+58\\
&=5\bigl[s^2-2(17/5)s+(17/5)^2\bigr]+58-5(17/5)^2\\
&=5(s-17/5)^2+58-289/5\\
&=5(s-17/5)^2+1/5.
\end{aligned}
$$

Thus $s=17/5$ uniquely minimizes $R$, with residuals $3-17/5=-2/5$ and $7-34/5=1/5$. Substitute $R=1/5$ and differentiate.

$$
\frac{\partial\ell}{\partial v}=-\frac1v+\frac{1}{10v^2}
=\frac{1-10v}{10v^2}.
$$

The sign changes from positive to negative at $v=1/10$. All maximizing triples are $(a,17/5-a,1/10)$ for real $a$.

**Can more data separate the weights?** For any number $h$, replacing the weights by $w_1+h,w_2-h$ preserves their sum. Every input therefore gives the same mean and the same distribution at fixed $v$. The individual weights are **unidentifiable**, meaning distinct values produce identical observable distributions. More rows using that same duplicated feature preserve the ambiguity.

<!-- page -->

### 9. Predict the next bit

There are five transitions between six bits. In the table R denotes a repeat and F denotes a flip. The first bit of each run has probability $1/2$. Multiply that by the five successive conditional probabilities.

| Run | Transitions | Repeats | Flips | Likelihood |
|:--|:--|--:|--:|:--|
| A | R F R R F | 3 | 2 | $p^3(1-p)^2/2$ |
| B | F F F R F | 1 | 4 | $p(1-p)^4/2$ |

For $p=0.8$, each flip has probability $1-0.8=0.2$. Therefore

$$
\begin{aligned}
L_A&=(0.8)^3(0.2)^2/2=0.512(0.04)/2=0.01024,\\
L_B&=(0.8)(0.2)^4/2=0.8(0.0016)/2=0.00064.
\end{aligned}
$$

The first string is $0.01024/0.00064=16$ times as likely. For independent bits with probability $q$ of a 1, each string contains three ones and three zeros. Both then have likelihood $q^3(1-q)^3$ for every $q$. That model discards the information in the ordering.

**Fit the two runs together.** Independent restarts give two initial factors of $1/2$. We have $3+1=4$ repeats and $2+4=6$ flips. For $0<p<1$,

$$
\begin{aligned}
L(p)&=L_A(p)L_B(p)=p^4(1-p)^6/4,\\
\ell(p)&=4\ln p+6\ln(1-p)-\ln4,\\
\ell'(p)&=\frac4p-\frac6{1-p}
=\frac{4(1-p)-6p}{p(1-p)}=\frac{4-10p}{p(1-p)}.
\end{aligned}
$$

The sign changes from positive to negative at $p=4/10=0.4$. Both endpoints give zero likelihood because the data contain both kinds of transition.

**Forget the restart.** Run A ends in 0 and B begins in 0. Joining them invents one repeat. There is now one initial factor $1/2$, five repeats and six flips. The log likelihood derivative becomes $5/p-6/(1-p)=(5-11p)/[p(1-p)]$. It changes sign from positive to negative at $p=5/11\approx0.454545$.

**A check on the model.** Every bit on its own is equally likely to be 0 or 1. The initial bit has this property. Whenever the previous bit has equal chances, the chance of a 1 next is $\tfrac12 p+\tfrac12(1-p)=\tfrac12$. The first term represents repeating a 1, the second flipping a 0. The same argument works at every step. Looking at single bits can miss a strong pattern in transitions.

<!-- page -->

### 10. Still running after four minutes

A record saying only that the time exceeds a known limit is **right-censored**. It tells us which side of the limit contains the completion time. The likelihood contribution is the probability of that whole region.

**Find the area to the right.** Write $S(t)=\Pr(Y>t)$, the **survival probability** at time $t$. Integrating a density over an interval gives its probability. To get the area up to a finite upper endpoint $M>t$, find a function whose derivative is the density. The chain rule gives

$$
\frac{d}{du}(-e^{-\lambda u})=-(-\lambda)e^{-\lambda u}=\lambda e^{-\lambda u}.
$$

Here $u$ is the time variable inside the integral. Evaluate this function at the upper endpoint, subtract its value at the lower endpoint and let $M$ increase without bound.

$$
\begin{aligned}
\Pr(t<Y\le M)
&=\int_t^M \lambda e^{-\lambda u}\,du\\
&=-e^{-\lambda M}-(-e^{-\lambda t})
=e^{-\lambda t}-e^{-\lambda M},\\
S(t)&=\lim_{M\to\infty}(e^{-\lambda t}-e^{-\lambda M})
=e^{-\lambda t}.
\end{aligned}
$$

The last exponential involving $M$ approaches zero because $\lambda>0$. At $t=0$ we get $S(0)=1$, as required.

**Use what each job tells us.** Each completed job supplies its density. Each unfinished job supplies $S(4)$. Independence permits multiplication. Since the records identify the jobs, we need no extra factor counting assignments of times to jobs.

$$
\begin{aligned}
L(\lambda)&=f(1)f(3)S(4)S(4)\\
&=(\lambda e^{-\lambda})(\lambda e^{-3\lambda})e^{-4\lambda}e^{-4\lambda}\\
&=\lambda^2 e^{-(1+3+4+4)\lambda}=\lambda^2 e^{-12\lambda},\\
\ell(\lambda)&=2\ln\lambda-12\lambda,\\
\ell'(\lambda)&=2/\lambda-12=(2-12\lambda)/\lambda.
\end{aligned}
$$

The denominator is positive. The numerator changes from positive to negative at $2=12\lambda$, giving $\hat\lambda=2/12=1/6$ per minute. The four jobs together were observed for twelve minutes of running time even though only four minutes passed on the clock.

<!-- page -->

### 10 continued · What information does a deadline provide?

**Generalize the rule.** Let job $i$ have completion time $Y_i$ and a fixed positive deadline $c_i$. Write $t_i=\min(Y_i,c_i)$ for the time observed. Let $d_i$ equal 1 when the job finished by its deadline and 0 when it was still running. The contribution of job $i$ is

$$
\begin{aligned}
d_i=1&\quad\Longrightarrow\quad f(t_i)=\lambda e^{-\lambda t_i},\\
d_i=0&\quad\Longrightarrow\quad S(t_i)=e^{-\lambda t_i}.
\end{aligned}
$$

Both expressions equal $\lambda^{d_i}e^{-\lambda t_i}$ because $\lambda^1=\lambda$ and $\lambda^0=1$. For $n$ independent jobs, let $d=\sum_{i=1}^n d_i$ count the completions and $T=\sum_{i=1}^n t_i$ be the total observed running time. Use $T>0$.

$$
\begin{aligned}
L(\lambda)&=\prod_{i=1}^n\lambda^{d_i}e^{-\lambda t_i}
=\lambda^{\sum_i d_i}e^{-\lambda\sum_i t_i}
=\lambda^d e^{-\lambda T},\\
\ell(\lambda)&=d\ln\lambda-\lambda T,\qquad
\ell'(\lambda)=\frac{d-\lambda T}{\lambda}.
\end{aligned}
$$

For $d>0$ the derivative changes from positive to negative at $\lambda=d/T$. Each job contributes time to the denominator. Only a known completion contributes to the numerator.

| Treatment of the two unfinished jobs | $d$ | $T$ in minutes | Fitted rate per minute |
|:--|--:|--:|--:|
| Keep both records as observed | 2 | $1+3+4+4=12$ | $2/12=1/6$ |
| Omit both records | 2 | $1+3=4$ | $2/4=1/2$ |
| Count both as finished at 4 | 4 | $1+3+4+4=12$ | $4/12=1/3$ |

Dropping the jobs erases eight minutes with no completions. Calling them complete invents two events. Both errors raise the fitted rate.

**No completions.** If $d=0$ then $\ell(\lambda)=-\lambda T$ decreases strictly since $\ell'(\lambda)=-T<0$. As $\lambda$ approaches zero from above, $L(\lambda)=e^{-\lambda T}$ approaches one. Every allowed positive rate gives a smaller likelihood. There is no maximizing rate in this model.

> **Bridge to Chapter 10.** Here we scored an answer by the probability or density a model assigned to it. Sometimes the training information is a relationship, such as two photos showing the same object. Chapter 10 will turn those relationships into losses that bring matching examples closer together and push mismatches apart.
