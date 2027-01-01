# Chapter 2 · Supervised, Unsupervised, Self-Supervised, and Reinforcement Learning

*The Bridges to AI: From First Model to Modern Transformers*

**Stage 1 · Learning setup**

## 1. Why it matters in AI

A listener skips the first recommendation on the way to work. Is that a mistake by the app?

A team trying to **predict skips** may have predicted this one perfectly. A team trying to **choose what to play** may wish it had offered a different track. A third team might be delighted that, two tracks later, the listener discovered a favorite artist. One tap on the screen means different things to the three teams.

Chapter 1 gave us a model, a prediction and a signed lease to check it against. Now we will ask a question that comes before choosing a model. **What tells the system that it is getting better?** We will call that information the **learning signal**.

### A real example from playlist recommendation

In the **ACM RecSys Challenge 2018**, Spotify released the Million Playlist Dataset for a task called *automatic playlist continuation*. A playlist is an ordered collection of tracks. Given partial information about a playlist, entrants recommended tracks to complete it. Organizers could compare recommendations with tracks kept out of view.

There is a useful distinction here. Recovering a track a person already chose is something we can check using saved records. Would a listener enjoy a different suggestion more? The hidden track alone cannot tell us. We would need evidence about what happens when the app offers alternatives.

### Four jobs for one music app

| Job | What would count as progress? |
|:--|:--|
| Estimate the chance of a skip | Better agreement with recorded skips and plays |
| Organize tracks by speed | Smaller differences within each group |
| Learn from the order of a playlist | Better guesses about what comes next |
| Pick a sequence of recommendations | Better outcomes over the whole session |

We will build a small version of each job using **synthetic records**, examples invented for teaching. The real challenge supplies the motivation. All calculations use numbers and category names that you can copy by hand.

By the end you will be able to fit four small models, explain where each gets its feedback, and catch a subtle error in an experiment that rewards an app for predicting what listeners do while claiming to improve what listeners experience.

<!-- page -->

## 2. Prerequisites and a short recap

### 2.1 From a record to a probability

A **feature** is information available to a model when it answers. A **label** is the recorded answer for a particular example. A **parameter** is a shared setting learned from examples. A **prediction** is the answer produced with those settings. Training chooses the settings. Inference uses them.

An **event** is something that may or may not happen. A **probability** is a number from 0 through 1 describing how likely an event is. A **binary** outcome has two possibilities. For this chapter a skip means that the listener presses “next” within 30 seconds. We will study completed observations with tracks longer than 30 seconds and no interruptions. Record 1 for a skip and 0 otherwise.

Let $Y$ name the outcome before we see it. Lowercase $y_i$ is the recorded value for example $i$. Let $X$ name the context, meaning facts available before playback. The expression

$$
P(Y=1\mid X=\text{commute})
$$

reads “the probability of a skip given that the context is a commute.” The letter $P$ stands for probability. The vertical bar means “given.” A **conditional probability** restricts attention to cases meeting the condition after the bar.

A **relative frequency** is a count divided by the number of opportunities. A hat indicates an estimate. With three skips among four commute plays, our estimate is

$$
\hat p=\frac{\text{commute skips}}{\text{commute plays}}
=\frac{3}{4}=0.75.
$$

Use the four commute plays as the denominator even if the log also contains a hundred home plays. The condition determines which records count. An estimate from four observations can be quite uncertain.

### 2.2 Averages and expectations

The **mean** of $m$ numbers $v_1,\ldots,v_m$, written $\bar v$, is their sum divided by their count. Here $m$ must be positive. The symbol $\sum$ means add the indicated terms.

$$
\bar v=\frac{1}{m}\sum_{i=1}^{m}v_i
=\frac{v_1+\cdots+v_m}{m}.
$$

An **expectation** is an average weighted by probabilities. Suppose a reward, a numerical score for an outcome, is 4 with probability $0.75$ and 0 with probability $0.25$. Write $R$ for the reward before we know its value and $\mathbb{E}[R]$ for its expectation.

$$
\mathbb{E}[R]=0.75\times4+0.25\times0=3+0=3.
$$

A single trial can give only 4 or 0. The expected value of 3 is a useful way to compare repeated choices, even though no single trial pays 3.

<!-- page -->

### 2.3 Measuring a miss

We will compare a number $v$ with a proposed answer $c$. Their signed difference is $v-c$. Its **absolute value** $|v-c|$ is the distance between them on a number line. Its **square** is the difference multiplied by itself.

| Observation $v$ | Proposal $c$ | Difference | Distance | Squared difference |
|--:|--:|--:|--:|--:|
| 60 | 64 | −4 | 4 | 16 |
| 64 | 64 | 0 | 0 | 0 |
| 70 | 64 | 6 | 6 | 36 |

A **loss** scores a mistake. A smaller loss is better. An **objective** is the overall quantity we choose to minimize or maximize. If we choose to minimize total squared differences, the objective for these three rows is $16+0+36=52$. Changing $c$ will change this score.

A square can never be negative. That fact will let us find the best value of a parameter without calculus. We will also use the distributive law. For any two numbers $u$ and $v$,

$$
\begin{aligned}
(u+v)^2&=(u+v)(u+v)\\
&=u(u+v)+v(u+v)\\
&=u^2+uv+vu+v^2\\
&=u^2+2uv+v^2.
\end{aligned}
$$

Replacing $v$ by $-v$ gives $(u-v)^2=u^2-2uv+v^2$. Keep this identity handy for Section 5.

### 2.4 Sequences and tables

A **sequence** is a list in which order matters. Let $z_t$ denote the item in position $t$ of a sequence of length $L$. When $L=3$, the items are $z_1,z_2,z_3$. There are two neighboring pairs, $(z_1,z_2)$ and $(z_2,z_3)$. The second item serves twice, first as an answer and then as a clue.

A **matrix** is a table of numbers. We give its shape as rows by columns. If a table named $N$ counts pairs, $N_{ij}$ is the entry in row $i$ and column $j$. We will use the row to say “from” and the column to say “to.” In mathematical text we count positions from 1. In Python the first position is 0.

> **A check before moving on.** A playlist has nine entries. Which entry has no next item inside that playlist? The ninth. That leaves eight usable neighboring pairs, even if some tracks repeat.

<!-- page -->

## 3. Intuition — four ways to learn at a record shop

Imagine training four new assistants at a record shop. Give each the same collection of records, sales receipts and listening notes. Change only the assignment.

The **first assistant** guesses whether a customer will skip a preview. You can uncover the customer’s recorded response after each guess. This is **supervised learning**. A recorded answer tells the assistant how a prediction compares with what happened.

The **second assistant** arranges records on two shelves so that tracks on each shelf have similar speeds. Nobody supplies the right shelf for each record. You still have to say what “similar” means. This is **unsupervised learning**.

The **third assistant** covers the next entry in an old playlist, guesses it, then slides the paper down one position. The exercise makes its own answer key out of the original sequence. This is **self-supervised learning**.

The **fourth assistant** chooses what to play at a listening station. The choice changes what the customer hears and may change what the customer wants next. The assistant learns from the consequences of a series of choices. This is **reinforcement learning**.

![Four tasks in a music app, each paired with its source of feedback.](figures/ch02-feedback.svg)

*Figure 2.1 · Follow each assignment across the page. A tag is a short description attached to a track, such as calm or energetic.*

### What the analogy leaves out

A shop assistant might do all four jobs in one afternoon. A real system can combine all four methods. A model can learn from hidden entries, then use a smaller collection of explicit responses to predict skips. That predictor can become one input to a system that chooses tracks.

Name the **particular learning step** you are analyzing. The product name, the programming library and the presence of a spreadsheet cannot settle the question.

<!-- page -->

## 4. Formal definitions

### 4.1 Supervised learning

A **training example** is a record used to fit a model. In supervised learning, example $i$ consists of features $\mathbf{x}_i$ and a target value $y_i$ for the task. The bold letter indicates that there may be several features. Let $n$ be the positive number of examples, $f$ the prediction rule and $\theta$ (theta) all its adjustable settings.

Write $\hat y_i=f_\theta(\mathbf{x}_i)$ for the prediction. Write $\ell$ (a script letter l) for a loss function that compares an observed value with a prediction. The average training loss $J$ is

$$
J(\theta)=\frac{1}{n}\sum_{i=1}^n \ell(y_i,\hat y_i).
$$

Training seeks settings that make $J$ small. In this chapter we can find exact answers. More complicated models may need many small adjustments.

**Regression** predicts a numerical quantity, like rent. **Classification** predicts which category applies, like skip or play. For a binary category we can estimate a probability first. A **threshold** is a cutoff used to turn that probability into a decision. With cutoff $0.5$, our rule predicts “skip” when the estimate is at least $0.5$.

Our skip model stores a number $p_g$ for each context $g$, such as commute or home. It uses the same number for all plays in that context. For one row we score the predicted probability by the squared difference

$$
\ell(y_i,p_g)=(y_i-p_g)^2.
$$

For a skip, a prediction of $0.8$ costs $(1-0.8)^2=0.04$. For a play without a skip, it costs $(0-0.8)^2=0.64$. The probability is useful even before we choose a threshold.

**Who provides a label?** A person may annotate a photograph, a sensor may record a temperature, or an app may record a skip. A separate human annotator is optional. In each case the task specifies an outcome to predict.

> **Prediction time matters.** A skip timestamp helps make the label. Using the timestamp as an input at the start of playback tells the predictor something from the future. This is the target leakage problem from Chapter 1.

<!-- page -->

### 4.2 Unsupervised learning

In **unsupervised learning** the system uses observations to discover or describe structure without a supplied answer for each example. **Clustering** means assigning observations to groups so that members of a group are similar according to a chosen rule.

Here each track has one feature, **tempo**, the number of beats per minute, abbreviated bpm. In this section $x_i$ is the tempo of track $i$. The groups are called **clusters**. A **center** is a number representing a cluster. A **cluster assignment** tells us which center represents a given track.

We will use **$K$-means**, a method that alternates between assigning each example to a nearest center and replacing each center with the mean of its group.

| Symbol | Meaning |
|:--|:--|
| $n$ | Number of tracks |
| $K$ | Number of clusters we choose in advance |
| $k$ | Cluster index from 1 through $K$ |
| $c_k$ | Center of cluster $k$, in bpm |
| $z_i$ | Cluster index assigned to track $i$ |
| $c_{z_i}$ | Center chosen for track $i$ |
| $\mathbf{z},\mathbf{c}$ | Lists of assignments and centers, respectively |

Define $J$ here as the sum of squared distances to the assigned centers.

$$
J(\mathbf{z},\mathbf{c})=\sum_{i=1}^n(x_i-c_{z_i})^2.
$$

If $x_i=74$, $z_i=2$ and $c_2=80$, the example contributes $(74-80)^2=(-6)^2=36$ squared bpm. We can compute the score without a supplied shelf number. Both the assignments and the centers are chosen during fitting.

**Who decides what matters?** We do. Choosing tempo makes two tracks at 100 bpm indistinguishable to this model even if their instrumentation differs completely. Choosing two clusters imposes a two-shelf organization. A low score tells us we found compact groups under this particular measurement. It gives no guarantee about whether a listener would put the tracks together.

We will use a fixed rule to settle equal distances, choosing the smaller cluster index. If a group has no tracks, its mean is undefined. Our implementation keeps its previous center in that case.

**Beyond clustering.** Other unsupervised tasks include finding a short numerical description of each record or estimating which observations are unusual. Their objectives can look quite different. The common feature is the absence of a supplied task answer for each record.

<!-- page -->

### 4.3 Self-supervised learning

A self-supervised task builds a question and its answer from the data itself. We deliberately hide or separate information and train the model to predict it from the part it may see.

We will use two tags, **C** for calm and **E** for energetic. The tags are already part of our example records. Our task concerns their order. We are not asking the system to listen to audio and invent tags.

Let $s_t$ be the tag in position $t$ of a playlist of length $L$. In a **next-item prediction** task the answer at position $t$ is the next tag $s_{t+1}$. The **prefix** is the part up to and including position $t$.

| Position $t$ | Visible prefix in C, C, E | Target $s_{t+1}$ |
|:--|:--|:--|
| 1 | C | C |
| 2 | C, C | E |
| 3 | C, C, E | No next tag |

For this chapter our predictor remembers just the final visible tag $s_t$. It discards the rest of the prefix. We generate $L-1$ examples by pairing each visible tag with its successor, stopping before the last tag.

Let $u$ be the current tag and $v$ be the next tag, each either C or E. Write $N_{uv}$ for the number of times $u$ is immediately followed by $v$ **within a playlist**. The total number of times $u$ has a successor is $N_{u\mathrm{C}}+N_{u\mathrm{E}}$. Define $q_u$ as our predicted probability of E next given $u$ now. Then $1-q_u$ is the predicted probability of C next.

One way to fit $q_u$ is to score an E target as 1 and a C target as 0, and use exactly the squared loss from Section 4.1. The identical arithmetic is the point. The answer key comes from shifting the playlist by one position.

### How the terms overlap

Self-supervised training uses a supervised prediction problem once the pairs have been built. It is also frequently grouped under unsupervised learning because making the pairs requires no new annotations. Both descriptions can be useful. Say what was hidden and how the answer was obtained.

A language model predicting the next piece of text uses the same basic idea. It can see a much longer prefix and choose among many more possible outcomes. Chapter 26 will build one. Our two-row table lets us study the source of its targets without first building a large network.

<!-- page -->

### 4.4 Reinforcement learning

An **agent** is the system choosing actions. Its **environment** is everything it interacts with. In our simulation the agent is a recommender and the environment is a simplified listener. An **episode** is one interaction from start to finish, here one session with two choices.

| Symbol | Meaning in the interaction |
|:--|:--|
| $t$ | Decision number, starting at 1 |
| $S_t$ | State, the information used to describe the situation before choice $t$ |
| $A_t$ | Action selected at that choice |
| $R_t$ | Reward received immediately after action $A_t$ |
| $S_{t+1}$ | Next state following the action |
| $T$ | Number of choices in the episode |

A **policy** is a rule for choosing an action from the available information. We use the Greek letter $\pi$ (pi) to name it. A **deterministic** policy always chooses the same action in the same state at a given time. A randomized policy can assign probabilities to different actions.

The **return** $G_t$ is the accumulated reward from decision $t$ onward. A **discount factor** $\gamma$ (gamma), chosen between 0 and 1 inclusive here, controls how much weight goes to later rewards. Starting with weight 1, multiply by $\gamma$ for each step of delay. With two decisions,

$$
G_2=R_2,\qquad G_1=R_1+\gamma R_2.
$$

The goal is to choose a policy with large expected return. We write this objective as $J(\pi)=\mathbb{E}_{\pi}[G_1]$. The subscript reminds us that the policy affects which actions and rewards we observe. Here a **larger** objective is better.

A **terminal state** ends the episode. No future rewards remain. An **action value** is the expected return from taking a particular action in a state and then following a specified policy. A learned table estimates that value. Our table $Q(s,a)$ uses lowercase $s$ and $a$ for a particular state and action. We will estimate values when the agent takes the best available continuation. Our state names also tell us which decision we are at.

**A reward is partial evidence.** If the agent recommends a familiar track and gets 2 points, that does not tell it how many points a different track would have earned. Trying an action to learn about its consequences is **exploration**. Choosing the action with the highest current estimate is **exploitation**.

A **bandit** is the simpler one-choice setting where the agent cares only about the reward for the current action and has no later decisions in that episode. The two-choice session will show what changes when one action affects what comes next.

<!-- page -->

## 5. Deriving the learning rules

### 5.1 Supervised learning — why the fraction of skips?

Suppose the model must give one probability $p$ to every example in a particular context. There are $m$ observed plays in this group, of which $h$ are skips. We assume $m>0$. Each $y_i$ is 0 or 1. We want to minimize the average squared prediction error $L(p)$ within this group.

**Step 1. Collect identical terms.** A skip contributes $(1-p)^2$ and a non-skip contributes $(0-p)^2$. There are $h$ of the former and $m-h$ of the latter.

$$
\begin{aligned}
L(p)&=\frac{1}{m}\sum_{i=1}^{m}(y_i-p)^2\\
&=\frac{h(1-p)^2+(m-h)(0-p)^2}{m}\\
&=\frac{h(1-2p+p^2)+(m-h)p^2}{m}\\
&=\frac{h-2hp+hp^2+mp^2-hp^2}{m}\\
&=\frac{h-2hp+mp^2}{m}\\
&=p^2-2\frac{h}{m}p+\frac{h}{m}.
\end{aligned}
$$

**Step 2. Expose the part that can change.** Call the observed fraction $r=h/m$. Add and subtract $r^2$. The total stays the same because the two new terms cancel. This operation is called **completing the square**.

$$
\begin{aligned}
L(p)&=p^2-2rp+r\\
&=p^2-2rp+r^2-r^2+r\\
&=(p-r)^2+r-r^2\\
&=(p-r)^2+r(1-r).
\end{aligned}
$$

**Step 3. Find the minimum.** Once the examples are recorded, $r(1-r)$ is fixed. The square $(p-r)^2$ is at least zero and equals zero precisely when $p=r$. The count $h$ lies between 0 and $m$, so $r$ is an allowed probability. The best fit is therefore

$$
\boxed{\hat p=\frac{h}{m}}.
$$

Every context has its own adjustable probability. Changing the commute probability leaves the home errors alone, so we can minimize each group separately. If $m=0$, no term in the loss constrains this probability. Returning zero would silently claim evidence for an answer we never measured.

<!-- page -->

### 5.2 Unsupervised learning — why choose the nearest center?

For two fixed centers $c_1$ and $c_2$, consider one tempo $x$. Its two possible contributions to the total score are $(x-c_1)^2$ and $(x-c_2)^2$. The other rows keep their assignments. Choosing the smaller contribution cannot increase their shared total.

For a precise boundary, suppose $c_1<c_2$. Assign the track to group 1 when its squared distance to center 1 is no greater than its squared distance to center 2. The symbol $\le$ means “less than or equal to.”

$$
\begin{aligned}
(x-c_1)^2&\le (x-c_2)^2\\
x^2-2xc_1+c_1^2&\le x^2-2xc_2+c_2^2\\
-2xc_1+c_1^2&\le -2xc_2+c_2^2\\
2xc_2-2xc_1&\le c_2^2-c_1^2\\
2x(c_2-c_1)&\le(c_2-c_1)(c_2+c_1).
\end{aligned}
$$

The last line uses $(c_2-c_1)(c_2+c_1)=c_2^2+c_2c_1-c_1c_2-c_1^2=c_2^2-c_1^2$. Since $c_2-c_1$ is positive we may divide both sides by it without reversing the inequality. Then divide by 2.

$$
2x\le c_2+c_1
\qquad\Longrightarrow\qquad
\boxed{x\le\frac{c_1+c_2}{2}}.
$$

The arrow means “therefore.” The boundary is the midpoint. With centers 60 and 74 the boundary is $(60+74)/2=67$. A track at 67 is equally far from both. Our tie rule assigns it to the first center.

**What if there are more centers?** Compute one squared distance per center. Scan those distances and keep the index of the smallest. This works without arranging the centers in order. For $K$ centers and $n$ tracks, the table of distances has $n$ rows and $K$ columns.

**What if two centers coincide?** When $c_1=c_2$, the division above would be division by zero. The original distance comparison still works. Every example is tied between these two centers, so the tie rule can leave one group empty. This is one reason to start with distinct values.

<!-- page -->

### 5.3 Unsupervised learning — why replace a center by the mean?

Fix the assignments this time. Pick one nonempty group with $m$ tempos $v_1,\ldots,v_m$. Call their mean $\bar v$. We want a center $c$ that minimizes the sum $D(c)$ of squared distances within this group.

**Step 1. Separate each difference into two pieces.** Adding and subtracting the mean changes nothing.

$$
v_i-c=v_i-\bar v+\bar v-c=(v_i-\bar v)+(\bar v-c).
$$

**Step 2. Square the sum and add over the group.** The quantity $\bar v-c$ is the same in every term, so it can come outside the sum.

$$
\begin{aligned}
D(c)&=\sum_{i=1}^m(v_i-c)^2\\
&=\sum_{i=1}^m\big[(v_i-\bar v)+(\bar v-c)\big]^2\\
&=\sum_{i=1}^m\big[(v_i-\bar v)^2+2(v_i-\bar v)(\bar v-c)+(\bar v-c)^2\big]\\
&=\sum_{i=1}^m(v_i-\bar v)^2
+2(\bar v-c)\sum_{i=1}^m(v_i-\bar v)+m(\bar v-c)^2.
\end{aligned}
$$

**Step 3. Remove the middle term.** The sum of the observations is $m\bar v$ by the definition of the mean. There are $m$ copies of $\bar v$ to subtract.

$$
\sum_{i=1}^m(v_i-\bar v)
=\sum_{i=1}^m v_i-\sum_{i=1}^m\bar v
=m\bar v-m\bar v=0.
$$

**Step 4. Read off the best center.** The first sum is $D(\bar v)$. Substitution gives

$$
\boxed{D(c)=D(\bar v)+m(\bar v-c)^2}.
$$

The last term is nonnegative and vanishes exactly at $c=\bar v$ because $m>0$. Thus the mean is the best center for a fixed nonempty group under squared distance.

### Put the two steps together

Assigning tracks to nearest centers cannot increase the score. Replacing centers by group means cannot increase it either. Repeat these two steps until nothing changes, with a limit on the number of rounds as a safeguard. A stable result can still be worse than one obtained from different starting centers. Exercise 8 gives a counterexample you can verify with five numbers.

<!-- page -->

### 5.4 Self-supervision — make the answers before fitting

Let a playlist be $(s_1,s_2,\ldots,s_L)$. At each step we want the current tag as input and the next tag as target. Take two copies and line them up with an offset of one position.

| Position | 1 | 2 | $\cdots$ | $L-1$ |
|:--|:--|:--|:--|:--|
| Input | $s_1$ | $s_2$ | $\cdots$ | $s_{L-1}$ |
| Target | $s_2$ | $s_3$ | $\cdots$ | $s_L$ |

There are $L$ possible starting positions. Remove the last because it has no successor. That leaves $L-1$ pairs when $L$ is positive. If a playlist has zero or one entry, it supplies no pairs.

**Step 1. Count separately inside each playlist.** For a current tag $u$, count how often its next tag is C and how often it is E. Denote these counts by $N_{u\mathrm C}$ and $N_{u\mathrm E}$. There are exactly two possible next tags, so the number of examples in this row is

$$
m_u=N_{u\mathrm C}+N_{u\mathrm E}.
$$

**Step 2. Translate the next tag into the binary problem.** Use a row with $m_u>0$. An empty row provides no evidence. Code E as 1 and C as 0. For all examples in row $u$, predict the same probability $q_u$ of E. The row’s average loss $L_u$ is

$$
\begin{aligned}
L_u(q_u)
&=\frac{N_{u\mathrm C}(0-q_u)^2+N_{u\mathrm E}(1-q_u)^2}{m_u}\\
&=\frac{N_{u\mathrm C}q_u^2+N_{u\mathrm E}(1-2q_u+q_u^2)}{m_u}\\
&=\frac{m_u q_u^2-2N_{u\mathrm E}q_u+N_{u\mathrm E}}{m_u}.
\end{aligned}
$$

**Step 3. Substitute the result of Section 5.1.** The skip count $h$ is replaced by the E count $N_{u\mathrm E}$ and $m$ by $m_u$. For $m_u>0$, the fitted probabilities are

$$
\hat q_u=\frac{N_{u\mathrm E}}{m_u},\qquad
1-\hat q_u=\frac{m_u-N_{u\mathrm E}}{m_u}
=\frac{N_{u\mathrm C}}{m_u}.
$$

The arithmetic is familiar. The new design choice is what to hide. If the predictor could read $s_{t+1}$ while predicting it, copying would give a perfect score and teach us nothing about what follows $s_t$.

<!-- page -->

### 5.5 Reinforcement learning — work backward from the last choice

Suppose the next state and reward are fixed for each state and action. Suppose also that the state contains everything needed to decide what happens next, including how many choices remain. Our small simulator satisfies both assumptions.

**Step 1. Write out the return.** An immediate reward gets weight 1. One delay contributes a factor $\gamma$. Two delays contribute $\gamma\times\gamma=\gamma^2$. With three choices,

$$
\begin{aligned}
G_3&=R_3,\\
G_2&=R_2+\gamma R_3=R_2+\gamma G_3,\\
G_1&=R_1+\gamma R_2+\gamma^2R_3\\
&=R_1+\gamma(R_2+\gamma R_3)=R_1+\gamma G_2.
\end{aligned}
$$

The pattern applies at every step. Set the return after the last choice to zero, $G_{T+1}=0$. Then $G_t=R_t+\gamma G_{t+1}$.

**Step 2. Decide what to do last.** A star on a value means “best achievable under the stated rules.” Let $r(s,a)$ be the immediate reward for choosing action $a$ in state $s$. At the last choice there is nothing left to earn.

$$
Q^*(s,a)=r(s,a)+\gamma\times0=r(s,a).
$$

Let $V^*(s)$ be the best return starting from state $s$. The operation $\max$ selects the greatest value among the available choices. Thus $V^*(s)=\max_a Q^*(s,a)$.

**Step 3. Move back one choice.** An action pays $r(s,a)$ and takes us to a particular next state $s'$ (read “s prime”). If we choose the best available action $a'$ there, the best remaining return is $V^*(s')$. Substituting into Step 1 gives

$$
\begin{aligned}
Q^*(s,a)&=r(s,a)+\gamma V^*(s')\\
&=r(s,a)+\gamma\max_{a'} Q^*(s',a').
\end{aligned}
$$

This relationship is a **Bellman optimality equation** for our deterministic setting. The terminal state has value zero. The maximizing action tells us what to do, while the maximum tells us what that choice is worth.

**Where does learning enter?** If a complete table of consequences is supplied, working backward is **planning**. Our code will instead try actions in a simulator and update a table from the resulting observations. With random rewards or transitions, one observation is rarely enough. We would need to estimate averages over possible outcomes.

<!-- page -->

## 6. Worked examples by hand

### Example 1 · Easy — a listener skips on the commute

A record of past interactions is called a **log**. Our log contains four commute plays and four home plays. The app knew the context before each recommendation. After playback it recorded 1 for a skip and 0 otherwise.

| Context | Outcomes in order | Skips | Observations |
|:--|:--|--:|--:|
| Commute | 1, 0, 1, 1 | 3 | 4 |
| Home | 0, 1, 0, 0 | 1 | 4 |

**Fit the parameters.** There are two adjustable probabilities. Divide the count of skips by the number of plays within each context.

$$
\begin{aligned}
\hat p_{\text{commute}}&=(1+0+1+1)/4=3/4=0.75,\\
\hat p_{\text{home}}&=(0+1+0+0)/4=1/4=0.25.
\end{aligned}
$$

**Check the fit.** On the commute, the three skips each contribute $(1-0.75)^2=0.0625$. The one non-skip contributes $(0-0.75)^2=0.5625$. At home the counts and costs exchange roles.

$$
\begin{aligned}
L_{\text{commute}}&=\frac{3(0.0625)+0.5625}{4}
=\frac{0.1875+0.5625}{4}=0.1875,\\
L_{\text{home}}&=\frac{0.5625+3(0.0625)}{4}
=\frac{0.75}{4}=0.1875.
\end{aligned}
$$

**Try a simpler rule.** If we ignore context, there are $3+1=4$ skips in $4+4=8$ plays. Our single probability is $4/8=0.5$. A skip now costs $(1-0.5)^2=0.25$ and a non-skip costs $(0-0.5)^2=0.25$. The average is $8\times0.25/8=0.25$. Including context lowers the training score by $0.25-0.1875=0.0625$ per play.

**Use the model.** Tomorrow morning, the context is commute. We predict a skip probability of $0.75$. With a threshold of $0.5$ we would predict “skip.” If the listener plays the track all the way through, the prediction incurs a loss of $0.5625$.

The model says something about this context under the old recommendations. It has no feature for track identity. Asked to choose between two tracks on the same commute, it gives them identical probabilities. Better prediction of skips in this log has given us no ranking of the two tracks.

<!-- page -->

### Example 2 · Medium — a track changes shelves

Six tracks have tempos of 60, 64, 74, 100, 104 and 108 bpm. We want two groups. Start with centers 60 and 74, both on the slow side. Can the procedure correct that start?

**Round 1.** The midpoint is $(60+74)/2=67$. Assign 60 and 64 to the left group. Assign 74, 100, 104 and 108 to the right group. Replace the centers with the means.

$$
\begin{aligned}
c_1&=(60+64)/2=124/2=62,\\
c_2&=(74+100+104+108)/4=386/4=96.5.
\end{aligned}
$$

**Round 2.** The boundary moves to $(62+96.5)/2=158.5/2=79.25$. The 74 bpm track crosses to the left group. Its distance to the left center is $74-62=12$. Its distance to the right center is $96.5-74=22.5$.

$$
\begin{aligned}
c_1&=(60+64+74)/3=198/3=66,\\
c_2&=(100+104+108)/3=312/3=104.
\end{aligned}
$$

![Three number lines show the 74 bpm track changing groups as the centers move from 60 and 74 to 62 and 96.5, then 66 and 104.](figures/ch02-clusters.svg)

*Figure 2.2 · Follow the track at 74 bpm down the page. Its measured speed never changes. Its nearest center does.*

**Round 3.** The boundary is $(66+104)/2=85$. All six tracks keep their groups. Recomputing the means gives 66 and 104 again. Stop.

<!-- page -->

### Example 2 continued · Audit the objective

A smaller within-group score was our goal. The numbers should confirm that the procedure moved in the right direction. Work with the total score in squared bpm.

**Initial assignment.** With centers 60 and 74 the six signed differences from the assigned centers are 0, 4, 0, 26, 30 and 34.

$$
\begin{aligned}
J_{\text{start}}&=0^2+4^2+0^2+26^2+30^2+34^2\\
&=0+16+0+676+900+1156=2748.
\end{aligned}
$$

**After moving the centers.** Use centers 62 and 96.5 while keeping the old assignments. In particular, 74 is still assigned to 96.5 for this calculation.

$$
\begin{aligned}
J_{\text{move}}&=(-2)^2+2^2+(-22.5)^2+3.5^2+7.5^2+11.5^2\\
&=4+4+506.25+12.25+56.25+132.25\\
&=715.
\end{aligned}
$$

**After moving the track.** Only the 74 bpm track switches. Its contribution falls from $506.25$ to $(74-62)^2=12^2=144$. Subtract the old contribution, then add the new one.

$$
J_{\text{switch}}=715-506.25+144=208.75+144=352.75.
$$

**Final centers.** With 66 and 104 the signed differences are $-6,-2,8,-4,0,4$. The score is

$$
\begin{aligned}
J_{\text{final}}&=(-6)^2+(-2)^2+8^2+(-4)^2+0^2+4^2\\
&=36+4+64+16+0+16=136.
\end{aligned}
$$

We can now see both mechanisms at work. The centers moved closer to their members. One member then found a better center. Every comparison used the same six observations. Nobody supplied a correct group number for the 74 bpm track.

**A new arrival.** A track at 86 bpm is $86-66=20$ bpm from the left center and $104-86=18$ bpm from the right. Give it to the right group. This is inference with frozen centers. If we chose to refit, the new observation could move a center again.

<!-- page -->

### Example 3 · Medium — a playlist writes its own answer key

Three playlists contain these tags. Each row starts a different playlist.

| Playlist | Tags | First pair | Second pair |
|:--|:--|:--|:--|
| A | C, C, E | C to C | C to E |
| B | C, E, E | C to E | E to E |
| C | E, C, E | E to C | C to E |

**Count.** Each playlist contributes $3-1=2$ pairs, giving $3\times2=6$. Read both pair columns. C goes to C once and to E three times. E goes to C once and to E once.

| Current tag | Next C | Next E | Total with a successor |
|:--|--:|--:|--:|
| C | 1 | 3 | 4 |
| E | 1 | 1 | 2 |

**Divide within rows.** Write $\hat P(v\mid u)$ for the estimated probability of next tag $v$ given current tag $u$. Using the counts gives

$$
\begin{aligned}
\hat P(\mathrm C\mid\mathrm C)&=1/(1+3)=1/4=0.25,\\
\hat P(\mathrm E\mid\mathrm C)&=3/(1+3)=3/4=0.75,\\
\hat P(\mathrm C\mid\mathrm E)&=1/(1+1)=1/2=0.50,\\
\hat P(\mathrm E\mid\mathrm E)&=1/(1+1)=1/2=0.50.
\end{aligned}
$$

**Predict.** A new playlist begins E, C. Our model uses the last visible tag, C. It assigns $0.75$ to E next and $0.25$ to C next. If the actual next tag is C, its binary target for “next is E” is 0. The squared miss is $(0-0.75)^2=0.5625$.

**Break the boundaries on purpose.** If we join A to B and B to C before forming pairs, A’s final E is followed by B’s first C. B’s final E is followed by C’s first E. The E row changes from $(1,1)$ to $(2,2)$. Its estimated probabilities happen to remain $0.5$ and $0.5$.

This bug survives a check of the probabilities. It fails a count check. The joined sequence has nine positions and eight pairs. Two pairs describe transitions that nobody recorded. Test the data construction as well as the fitted model.

<!-- page -->

### Example 4 · Hard — a recommendation with a delayed benefit

We simulate two recommendations. The agent can play something **Familiar** or offer a **Discovery**. “Tired” and “Curious” are names chosen for two simulated states. They are fully visible to our agent. We make no claim that an app can read someone’s actual mood.

Each choice earns the points printed beside it. The points are invented for this exercise. The session ends after the second choice. Let $\gamma=0.8$.

![Familiar at the start earns two and leads to Tired, while Discovery earns zero and leads to Curious. The best second rewards there are one and four respectively.](figures/ch02-sessions.svg)

*Figure 2.3 · Each path represents a two-choice session. The points on a branch belong to that choice alone.*

**Start at the end.** In Tired the better second action is Discovery. In Curious the better second action is Familiar. The greatest rewards available in these states are

$$
\begin{aligned}
V^*(\text{Tired})&=\max(0,1)=1,\\
V^*(\text{Curious})&=\max(4,2)=4.
\end{aligned}
$$

**Compare the first actions.** The first Familiar reward is 2. The first Discovery reward is 0. Add the discounted value of each resulting state.

$$
\begin{aligned}
Q^*(\text{Start},\text{Familiar})&=2+0.8\times1=2.8,\\
Q^*(\text{Start},\text{Discovery})&=0+0.8\times4=3.2.
\end{aligned}
$$

Discovery first, then Familiar, wins by $3.2-2.8=0.4$ points. A policy that chooses only the largest immediate reward would take Familiar first and lose the opportunity to visit Curious.

<!-- page -->

### Example 4 continued · What can the agent learn by trying?

The diagram gives **us** every possible outcome. Let the agent see just one path per trial. Begin with a table of zeros. In each trial, record both choices. Afterward, update the second choice first, then the first choice.

The second choice goes directly to the end, so its table entry becomes the observed second reward. The first choice gets its observed reward plus $0.8$ times the largest current entry in the state it reached. We are using an **update**, a rule for replacing an old estimate with a new one.

| Trial | Actions in order | Rewards in order | Updated first-action entry |
|:--|:--|:--|:--|
| 1 | Familiar, Familiar | 2, 0 | Familiar gets $2+0.8(0)=2$ |
| 2 | Familiar, Discovery | 2, 1 | Familiar gets $2+0.8(1)=2.8$ |
| 3 | Discovery, Familiar | 0, 4 | Discovery gets $0+0.8(4)=3.2$ |
| 4 | Discovery, Discovery | 0, 2 | Discovery gets $0+0.8(4)=3.2$ |

Why does the last update still use 4? We experienced a second reward of 2 in that trial. We already know that Familiar earns 4 in Curious. Our table asks how much we can earn **if we make the best known choice next**. The actual return on trial 4 is only $0+0.8(2)=1.6$.

These updates are a special case of **Q-learning**, a way to learn action values from experienced transitions. We replace an entry completely because this simulator always gives the same outcome for the same choice in the same state. Both actions are tried in both second states. The backward order lets the latest evidence reach the first decision immediately. Four trials are enough for this particular table.

### How patient does the agent have to be?

Leave $\gamma$ unknown. For Discovery to win strictly, its best return must exceed Familiar’s. The symbol $>$ means “greater than.”

$$
\begin{aligned}
0+4\gamma&>2+\gamma\\
4\gamma-\gamma&>2+\gamma-\gamma\\
3\gamma&>2\\
\gamma&>2/3.
\end{aligned}
$$

The two choices tie at $2/3$. Below that value, Familiar wins. The simulated listener and reward table never changed. We changed how the agent values the future. Choosing an objective is part of designing the system.

<!-- page -->

## 7. Python — four small learners

### 7.1 NumPy from scratch · Fit skip probabilities

Run the code blocks in Section 7 in order, in one notebook or Python file. **NumPy** supplies numerical arrays and **PyTorch** supplies tensors, its version of numerical arrays. We will implement each learning rule with ordinary array operations. No audio, external dataset or graphics processor is required.

Use Python 3.10 or later. If you are starting with a fresh environment, run `python -m pip install numpy torch` in its terminal. We tested these examples with Python 3.12.14, NumPy 2.3.5 and PyTorch 2.16.0 on a CPU. A Python `assert` checks a condition and raises an error when it fails. The numerical checks below compare our code with the hand calculations.

Code commute as 0 and home as 1. These numbers are identifiers. Their numerical difference carries no information about how alike the two contexts are.

```python
import numpy as np

context = np.array([0, 0, 0, 0, 1, 1, 1, 1])
skips = np.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=float)

def rates_np(group, outcome, groups):
    if group.shape != outcome.shape:
        raise ValueError("One outcome per context is required")
    if not np.isin(group, np.arange(groups)).all():
        raise ValueError("Unknown context")
    result = np.zeros(groups)
    for g in range(groups):
        part = outcome[group == g]
        if part.size == 0:
            raise ValueError("No evidence for this context")
        result[g] = part.sum() / part.size
    return result

rates = rates_np(context, skips, 2)
predictions = rates[context]
loss = ((skips - predictions) ** 2).mean()
np.testing.assert_allclose(rates, [0.75, 0.25])
np.testing.assert_allclose(loss, 0.1875)
print(rates.tolist(), loss)
```

Expected output

```text
[0.75, 0.25] 0.1875
```

The comparison `group == g` creates a **mask**, an array of true or false values. Using it inside brackets selects the matching rows. The call `np.isin` checks membership in a list of allowed values. The expression `rates[context]` looks up one probability for each row. Python writes “squared” as `** 2`.

<!-- page -->

### 7.2 NumPy · Alternate assignments and means

Create a table of distances using **broadcasting**, the reuse of entries across dimensions of length one. The expression `x[:, None]` converts a one-dimensional array of six tempos to six rows with one column. The expression `centers[None, :]` places two centers in one row. Subtraction yields all twelve differences in a table of shape `(6, 2)`.

```python
tempo = np.array([60, 64, 74, 100, 104, 108], dtype=float)

def cluster_np(x, initial, limit=50):
    centers = np.array(initial, dtype=float)
    for step in range(limit):
        distances = (x[:, None] - centers[None, :]) ** 2
        group = distances.argmin(axis=1)
        updated = centers.copy()
        for k in range(len(centers)):
            members = x[group == k]
            if members.size:
                updated[k] = members.sum() / members.size
        if np.array_equal(centers, updated):
            cost = ((x - centers[group]) ** 2).sum()
            return centers, group, cost
        centers = updated
    raise RuntimeError("Centers still moving at the round limit")

centers, groups, cost = cluster_np(tempo, [60, 74])
np.testing.assert_allclose(centers, [66, 104])
np.testing.assert_array_equal(groups, [0, 0, 0, 1, 1, 1])
np.testing.assert_allclose(cost, 136)
print(centers.tolist(), groups.tolist(), cost)
```

Expected output

```text
[66.0, 104.0] [0, 0, 0, 1, 1, 1] 136.0
```

The method `argmin(axis=1)` returns the column index of a smallest entry in each row. The first such column wins a tie. The method `copy()` gives us a separate array in which to put the new centers. An empty group keeps its old center.

**Why check exact equality here?** When the memberships repeat, our small arrays repeat the same operations on the same numbers in the same order. These examples settle exactly. Large numerical implementations often stop when changes fall below a chosen tolerance.

**Check a single row.** For the new tempo 86, the squared distances to the final centers are $20^2=400$ and $18^2=324$. The minimum is 324. Its index is 1 in Python, corresponding to the second cluster in the text.

<!-- page -->

### 7.3 NumPy · Build the next-tag table

Encode C as 0 and E as 1. For a sequence called `seq`, the slice `seq[:-1]` drops its last entry. The slice `seq[1:]` drops its first. Pair the two slices **inside** the loop over playlists. The function `zip` matches corresponding positions.

```python
lists = [[0, 0, 1], [0, 1, 1], [1, 0, 1]]

def next_np(playlists):
    counts = np.zeros((2, 2), dtype=int)
    for seq in playlists:
        for u, v in zip(seq[:-1], seq[1:], strict=True):
            if u not in (0, 1) or v not in (0, 1):
                raise ValueError("Only C and E are allowed")
            counts[u, v] += 1

    totals = counts.sum(axis=1, keepdims=True)
    if (totals == 0).any():
        raise ValueError("A tag has no observed successor")
    return counts, counts / totals

counts, probs = next_np(lists)
expected = sum(max(len(seq) - 1, 0) for seq in lists)
assert counts.sum() == expected == 6
np.testing.assert_array_equal(counts, [[1, 3], [1, 1]])
np.testing.assert_allclose(probs.sum(axis=1), [1, 1])
np.testing.assert_allclose(probs, [[0.25, 0.75], [0.5, 0.5]])
print(counts.tolist())
print(probs.tolist())
```

Expected output

```text
[[1, 3], [1, 1]]
[[0.25, 0.75], [0.5, 0.5]]
```

**Why keep the extra dimension?** The expression `counts.sum(axis=1, keepdims=True)` produces a column with entries 4 and 2. The shape is `(2, 1)`. During division every entry of the first row is divided by 4 and every entry of the second row by 2.

Without `keepdims=True`, the totals would have shape `(2,)`. NumPy would line them up with the last dimension and divide the first **column** by 4 and the second by 2. The first row would become $(1/4,3/2)=(0.25,1.5)$. A probability of 1.5 is impossible. The check that each row sums to 1 protects us against this particular mistake.

<!-- page -->

### 7.4 NumPy · Interact with a two-choice simulator

Give Start, Tired and Curious the row numbers 0, 1 and 2. Give Familiar and Discovery the column numbers 0 and 1. The simulator accepts one state and one action. It returns the next state and the reward. Python’s `None` marks the end of the session.

The list of trials fixes an exploration schedule. Only the simulator contains the reward rules. The learner receives the results of the actions it tries.

```python
def step(state, action):
    if state == 0:
        return (1, 2.0) if action == 0 else (2, 0.0)
    if state == 1:
        return None, (0.0, 1.0)[action]
    if state == 2:
        return None, (4.0, 2.0)[action]
    raise ValueError("Session has ended")

trials = [(0, 0), (0, 1), (1, 0), (1, 1)]

def learn_np(schedule, gamma):
    Q = np.zeros((3, 2))
    for first, second in schedule:
        middle, r1 = step(0, first)
        end, r2 = step(middle, second)
        assert end is None
        Q[middle, second] = r2
        Q[0, first] = r1 + gamma * Q[middle].max()
    return Q

Q = learn_np(trials, 0.8)
np.testing.assert_allclose(Q, [[2.8, 3.2], [0, 1], [4, 2]])
policy = Q.argmax(axis=1)
assert policy.tolist() == [1, 1, 0]
print(Q.tolist())
print(policy.tolist())
```

Expected output

```text
[[2.8, 3.2], [0.0, 1.0], [4.0, 2.0]]
[1, 1, 0]
```

The method `max()` returns a value. The method `argmax` returns an index. The policy has three entries because we specify an action for every possible state, including Tired. Following the policy from Start visits only Start and Curious.

**Try incomplete exploration.** With just the first two trials the Start row is $[2.8,0]$. The second zero is an untouched initial estimate. A rule that always takes the current winner could miss the better path indefinitely.

<!-- page -->

### 7.5 PyTorch · Estimate rates and cluster tempos

Now repeat the calculations using PyTorch tensors. We use `torch.float64` for numbers that may have fractional parts. Integer tensors select rows. The method `torch.from_numpy` shares storage with a NumPy array, so we leave the shared input tensors unchanged.

First, calculate the two group averages. The earlier NumPy calculation supplies a check on the result.

```python
import torch

dtype = torch.float64
ctx = torch.from_numpy(context)
outcome = torch.from_numpy(skips)
pieces = [outcome[ctx == g] for g in range(2)]
assert all(part.numel() > 0 for part in pieces)
pt_rates = torch.stack([part.mean() for part in pieces])
pt_loss = (outcome - pt_rates[ctx]).square().mean()
torch.testing.assert_close(pt_rates, torch.from_numpy(rates))
torch.testing.assert_close(pt_loss, torch.tensor(loss, dtype=dtype))
print(pt_rates.tolist(), pt_loss.item())
```

The method `numel()` counts entries, `stack` combines scalar tensors into a vector, and `item()` extracts one number. The printed rates are `[0.75, 0.25]` and the loss is `0.1875`.

Next, implement the two alternating steps again. PyTorch uses `dim` where NumPy used `axis`. The method `clone()` creates a separate tensor.

```python
def cluster_torch(x, initial, limit=50):
    c = torch.tensor(initial, dtype=x.dtype)
    for step_id in range(limit):
        dist = (x[:, None] - c[None, :]).square()
        z = dist.argmin(dim=1)
        new = c.clone()
        for k in range(len(c)):
            part = x[z == k]
            if part.numel():
                new[k] = part.mean()
        if torch.equal(c, new):
            return c, z, (x - c[z]).square().sum()
        c = new
    raise RuntimeError("Round limit reached")

pt_c, pt_z, pt_cost = cluster_torch(torch.from_numpy(tempo), [60, 74])
torch.testing.assert_close(pt_c, torch.from_numpy(centers))
assert pt_z.tolist() == groups.tolist()
assert pt_cost.item() == cost == 136
```

The final three checks compare the centers, all six assignments and the overall score. Checking only the score could miss a swap in the order of the centers.

<!-- page -->

### 7.6 PyTorch · Learn from playlists and experience

Start the tag counts at zero. Iterate over exactly the same playlist boundaries. The PyTorch spelling for retaining the summed dimension is `keepdim=True`. The call `to(dtype)` converts integer counts to the desired numerical format before division.

```python
def next_torch(playlists):
    table = torch.zeros((2, 2), dtype=torch.long)
    for seq in playlists:
        for u, v in zip(seq[:-1], seq[1:], strict=True):
            if u not in (0, 1) or v not in (0, 1):
                raise ValueError("Only C and E are allowed")
            table[u, v] += 1
    totals = table.sum(dim=1, keepdim=True)
    if (totals == 0).any():
        raise ValueError("Missing evidence for a row")
    return table, table.to(dtype) / totals

pt_counts, pt_probs = next_torch(lists)
assert pt_counts.sum().item() == 6
assert pt_counts.tolist() == counts.tolist()
torch.testing.assert_close(pt_probs, torch.from_numpy(probs))
print(pt_probs.tolist())
```

The result is `[[0.25, 0.75], [0.5, 0.5]]`. Now reset the action values to zero and collect new observations from the same two-step simulator. The only shared parts are the environment and the trial schedule.

```python
def learn_torch(schedule, gamma):
    values = torch.zeros((3, 2), dtype=dtype)
    for first, second in schedule:
        middle, r1 = step(0, first)
        end, r2 = step(middle, second)
        assert end is None
        values[middle, second] = r2
        values[0, first] = r1 + gamma * values[middle].max()
    return values

pt_Q = learn_torch(trials, 0.8)
torch.testing.assert_close(pt_Q, torch.from_numpy(Q))
assert pt_Q.argmax(dim=1).tolist() == [1, 1, 0]
assert learn_torch(trials, 0.5)[0].argmax().item() == 0
print(pt_Q.tolist())
```

The printed table is `[[2.8, 3.2], [0.0, 1.0], [4.0, 2.0]]`. The extra check with $\gamma=0.5$ tests the other side of the $2/3$ boundary. Familiar now gives $2+0.5\times1=2.5$, beating Discovery’s $0+0.5\times4=2$.

<!-- page -->

## 8. Common mistakes

### Confusing the source of an answer with its format

**“There is a target column, so a person must have labeled it.”** In the playlist task we created a target column by shifting the sequence. Document the rule that made the column. Check which entries were visible at prediction time.

**“Nobody labeled the groups, so any grouping is just as good.”** For fixed features, a fixed number of groups and a fixed score, some assignments are measurably better. But reducing a tempo score cannot establish that listeners like the groups. Test the actual use of the groups separately.

**“A probability of 0.75 means the next person will skip.”** It leaves room for both outcomes. The estimate is based on just four observations. Track the numerator and denominator together. A ratio of $3/4$ and a ratio of $300/400$ have the same value but come from very different amounts of evidence.

### Letting a convenient number answer the wrong question

**“A perfect predictor is a perfect recommender.”** A model that recognizes a listener about to leave may correctly predict a skip for every possible song. To select a track, the system needs information about how different actions might change the outcome.

**“A skip means the listener disliked the track.”** A listener may be testing headphones or looking for a specific song. A **proxy** is a measurable substitute for the result we really care about. A recorded skip is an event. Treating it as evidence of dissatisfaction adds an assumption. Ask for independent evidence before relying on that assumption.

**“If a value is zero, the action must be worthless.”** A zero in a newly initialized table may mean the agent has never tried the action. Keep a separate count of visits. In a random environment, update estimates using repeated experience. Replacing a value with the most recent reward alone can make a good action look bad after one unlucky trial.

### Losing information at the data boundary

**“The sequence code runs, so the pairs must be correct.”** Count the expected number of pairs in each playlist before merging the counts. Example 3 gave the correct probabilities from an incorrect set of examples.

**“Each group has a number, so it has a meaning.”** A second run of clustering may exchange group 0 and group 1. Identify the slower group by its center. Attaching an interpretation to the index alone can reverse the meaning of every later prediction.

> **A useful review question.** Which evidence would still be missing even if the current training score were perfect? For a recommendation, one missing fact is the response the same listener would have had to the action we did not take.

<!-- page -->

## 9. Ten exercises

Work through the questions before opening the [full solutions](#solutions-to-the-ten-exercises) at the end. Whenever you give a number, say which observations or assumptions made the calculation possible.

### Easy · Identify the learning signal

**1. Four jobs at a library.** A library wants to do each of the following. For each job, name the most useful learning category and say exactly what tells the learner how it is doing.

1. Predict whether a loan will be returned late using past due dates and return dates.
2. Arrange books into groups by the similarity of their borrowing histories, with no supplied group numbers.
3. Hide the last title in each reader’s checkout sequence and guess it from earlier titles.
4. Select a series of reading suggestions, observing which suggestions are borrowed and whether the reader returns for more.

**2. Two kinds of correctness.** A model gives skip probability $0.6$ to every track on a particular trip. Four outcomes are $1,0,1,0$. With a threshold of $0.5$, how many hard decisions, meaning yes-or-no predictions, are correct? Compute the average squared loss. Find the best constant probability for those four outcomes and recompute the loss.

**3. Count before training.** Five playlists have lengths 0, 1, 2, 4 and 5. How many neighboring pairs do they contribute separately? How many would a program create if it joined all five first? Account for the excess. Why is “subtract one for each playlist” unsafe here?

### Medium · Calculate and diagnose

**4. A quiet context.** A log records five skips in six workout plays and one skip in two reading plays. There are no sleep plays. Estimate the two supported conditional probabilities and the pooled probability, meaning the estimate obtained by ignoring context. A programmer reports zero for sleep. Explain the problem and propose a temporary prediction that you can defend.

**5. One round on a number line.** A collection has tempos $60,70,80,100$. Start with centers 60 and 100. Use the lower-index center for ties. Give the initial groups, the updated means and the score before and after replacing the centers. Check whether the next assignment changes.

**6. What follows a calm tag?** Use two playlists, (C, E, C) and (C, C, E). Compute the complete table of current and next tag counts. Convert it to probabilities. Now repeat after incorrectly joining the lists. Which probabilities change? Does the most likely next tag after C change?

**7. A shorter horizon.** Use the two-step simulator in Figure 2.3 with $\gamma=0.4$. Calculate the returns for all four action sequences. Find the best first action and explain why it differs from the answer in Example 4.

<!-- page -->

### Hard · Challenge the assumptions

**8. Two stable answers.** Five tracks have tempos $60,62,67,72,77$. Consider the following proposed groupings.

| Grouping | Left cluster | Right cluster |
|:--|:--|:--|
| A | 60, 62 | 67, 72, 77 |
| B | 60, 62, 67 | 72, 77 |

1. Find the two centers for each grouping.
2. Use the midpoint rule to prove that another assignment round leaves each grouping unchanged.
3. Compute both total squared distances. Is every stable answer the best possible answer?
4. Write a NumPy check using `cluster_np` from Section 7.2. Explain what practical step you would take if you could afford several runs.

**9. A misleadingly good test.** An engineer constructs examples from one sequence C, E, C, C. The task is to predict the next tag. Each input contains the current tag and the next tag. The target is 1 when the next tag is E and 0 otherwise.

1. List the three input pairs and labels. Give a rule with zero loss.
2. Explain why this rule cannot serve the intended prediction at playback time.
3. Remove the unavailable feature. Fit the best probability using only the current tag. Compute the average squared loss across the three pairs.
4. The engineer says the first model must be better because its loss is smaller. Write a two-sentence response. Describe how you would check the repaired model on genuinely new playlists.

**10. An uncertain second step.** Change the simulator in Figure 2.3. Familiar first still gives 2 and leads to Tired. Discovery first gives 0 and leads to Curious with probability $p$ and Tired with probability $1-p$. The agent sees which state it reaches before choosing again. The second-choice rewards stay fixed. Use $\gamma=0.8$.

1. Derive the expected return of each first choice assuming the best second choice.
2. Find the exact range of $p$ for which Discovery is strictly better.
3. Ten Discovery trials produce Curious eight times. Use the observed fraction to make a tentative choice. Determine whether one fewer or one more Curious outcome would reverse it.
4. A separate log contains only Familiar first choices. Can you infer $p$ from it without extra assumptions? What evidence would help?

> **A test of understanding.** In Exercise 9 you removed an answer that was too easy to see. In Exercise 10 you needed information you could never observe from the available actions. Describe the difference in your own words.

<!-- page -->

## 10. One-page summary and mini project

### The chapter on one page

**Begin with the question.** What is the system allowed to see, what must it produce, and what information lets it revise its settings? Answer for one learning step at a time.

| Learning setup | What the system learns | Source of evidence |
|:--|:--|:--|
| Supervised | Predict a specified outcome | A recorded task label |
| Unsupervised | Describe structure in the inputs | An objective such as group compactness |
| Self-supervised | Predict a hidden part of a record | A target constructed from the record |
| Reinforcement | Choose actions over time | Rewards and resulting states |

**Supervised.** With $h$ skips in $m>0$ plays in a context, the best constant probability under squared loss is $r=h/m$. Completing the square gives $L(p)=(p-r)^2+r(1-r)$. The minimum occurs at $p=r$. With no trials, the ratio is undefined.

**Unsupervised.** For tempo $x_i$ assigned to center $c_{z_i}$, the cost is $(x_i-c_{z_i})^2$. Choose nearest centers, then move each center to the mean of its assigned tracks if it has any. Both steps leave the total cost unchanged or lower. Several stable results can exist. Cluster numbers are arbitrary.

**Self-supervised.** A playlist of positive length $L$ gives $L-1$ neighboring pairs. Use the current tag as input and the next as target. Count transitions within each playlist. Divide each row by its own total if positive. The target construction distinguishes this task from predicting a separately recorded outcome, even when the same loss is used.

**Reinforcement.** A policy chooses an action in a state. Its return includes current reward and discounted future reward. The terminal value is zero. For known deterministic transitions, compute the best action values backward.

$$
G_t=R_t+\gamma G_{t+1},
\qquad
Q^*(s,a)=r(s,a)+\gamma\max_{a'}Q^*(s',a').
$$

For our two-step learner, experience supplied the transitions and rewards. With uncertain outcomes we need averages. An untried action has an unknown value even if its initial table entry is zero.

**Keep three checks close.** Count how many examples each step constructs. Hide information that arrives after the decision. Distinguish predicting a recorded choice from improving a new choice.

> **Explain it without the vocabulary.** One assistant checks a receipt, one organizes a shelf, one hides the next entry, and one chooses what to offer and watches what happens. Which assistant can change the evidence it will see next?

<!-- page -->

### Mini project · Two recommendations from the same catalog

**Time budget** · About 30 minutes. Use the Section 7 functions. The small dataset below is all you need.

A music app has two buttons. **Continue** guesses the kind of track a playlist creator would add next. **Avoid a skip** selects the group with the lower observed skip rate. The product team expects the buttons to recommend the same group after a slow track. Test that expectation.

### The records

Each catalog ID is a Python index. The skip column records one earlier exposure per track under a previous recommendation system. A 1 is a skip. For this experiment use the two tempo groups as tags, S for slower and F for faster. Tempo alone cannot determine whether music sounds calm or energetic, so we have changed the names of the tags.

| Track ID | 0 | 1 | 2 | 3 | 4 | 5 |
|:--|--:|--:|--:|--:|--:|--:|
| Tempo in bpm | 60 | 64 | 74 | 100 | 104 | 108 |
| Skip | 0 | 1 | 0 | 0 | 1 | 1 |

The playlist creator built three sequences of IDs, $[0,1,3]$, $[2,4,5]$ and $[3,0,4]$. Keep them separate. Four additional two-track playlists, $[1,5]$, $[2,3]$, $[4,0]$ and $[5,4]$, have been set aside. Use each first ID to predict the speed group of its second ID. Do not use the extra four pairs to fit or change any settings.

### Your task

1. Group the tracks by tempo using starting centers 60 and 74. Attach S to the smaller fitted center. Check that reversing the starting centers leaves the named groups unchanged.
2. Fit the skip probability of each group from the six recorded outcomes. Which group would **Avoid a skip** choose?
3. Translate the three training playlists into S and F. Fit a table of next-group probabilities. Which group would **Continue** choose after S?
4. Compare that table with a simple **baseline**, a rule used as a reference. The baseline always predicts the fraction of training successors that were F. Score both rules by average squared error on the four untouched pairs. Check the scores in both NumPy and PyTorch.
5. Write a short note explaining the disagreement. Suggest a reward and a way to collect evidence if the team wants to optimize a whole listening session.

**Deliverable.** Submit the two probabilities for each button, both evaluation scores, and the note. State which observations are outcomes of earlier recommendations and which came from hiding playlist entries.

<!-- page -->

### Mini project · Reference implementation

Run after Section 7. The helper `speed_tags` compares each cluster index with the index of the higher center. Converting the resulting true or false values to integers gives 1 for faster and 0 for slower. This requires two distinct fitted centers.

```python
def speed_tags(initial):
    c, z, _ = cluster_np(tempo, initial)
    assert len(c) == 2 and c[0] != c[1]
    return (z == c.argmax()).astype(int)

tags = speed_tags([60, 74])
np.testing.assert_array_equal(tags, speed_tags([74, 60]))
assert tags.tolist() == [0, 0, 0, 1, 1, 1]

past_skips = np.array([0, 1, 0, 0, 1, 1])
skip_rate = rates_np(tags, past_skips, 2)
training = [[0, 1, 3], [2, 4, 5], [3, 0, 4]]
tag_lists = [tags[ids].tolist() for ids in training]
pair_counts, follow = next_np(tag_lists)
base_rate = pair_counts[:, 1].sum() / pair_counts.sum()
assert skip_rate.argmin() == 0
assert follow[0].argmax() == 1
np.testing.assert_allclose(skip_rate, [1/3, 2/3])
np.testing.assert_allclose(follow[0], [1/4, 3/4])

held = np.array([[1, 5], [2, 3], [4, 0], [5, 4]])
current = tags[held[:, 0]]
actual_fast = tags[held[:, 1]]
guesses = follow[current, 1]
constant = np.full(len(current), base_rate)

def compare_score(pred, actual):
    assert pred.shape == actual.shape
    score = ((pred - actual) ** 2).mean()
    p = torch.from_numpy(pred)
    y = torch.from_numpy(actual)
    check = (p - y).square().mean().item()
    np.testing.assert_allclose(score, check)
    return score

using_tag = compare_score(guesses, actual_fast)
ignoring_tag = compare_score(constant, actual_fast)
np.testing.assert_allclose([using_tag, ignoring_tag], [5/32, 7/36])
print(round(using_tag, 5), round(ignoring_tag, 5))
```

The result is `0.15625 0.19444`. The expression `follow[current, 1]` looks up the F column for every current group. The second IDs enter only the comparison with the fixed guesses. The number 1 in the column index means “predict F” for every row.

<!-- page -->

### Mini project · Reconstruct the recommendation

**Avoid a skip.** The slower tracks have recorded outcomes $0,1,0$. The faster tracks have outcomes $0,1,1$. The fitted rates are $(0+1+0)/3=1/3$ and $(0+1+1)/3=2/3$. The smaller rate belongs to S.

**Continue.** The training playlists become (S, S, F), (S, F, F) and (F, S, F). After S, the next group is S once and F three times. Therefore the next-group probabilities are $1/4$ for S and $3/4$ for F. The larger probability belongs to F. After F, the two possibilities are equally frequent.

**Score the forecasts.** Four of the six training successors are F, so the baseline gives $4/6=2/3$ to F every time. On the four untouched pairs the current groups are S, S, F, F. The next groups are F, F, S, F. Write 1 for a faster successor and 0 otherwise.

| Current group | Target | Table estimate of F | Squared miss | Baseline squared miss |
|:--|--:|--:|--:|--:|
| S | 1 | $3/4$ | $1/16$ | $1/9$ |
| S | 1 | $3/4$ | $1/16$ | $1/9$ |
| F | 0 | $1/2$ | $1/4$ | $4/9$ |
| F | 1 | $1/2$ | $1/4$ | $1/9$ |

The average losses, written $L_{\text{table}}$ and $L_{\text{base}}$, are

$$
\begin{aligned}
L_{\text{table}}&=\frac{1/16+1/16+1/4+1/4}{4}
=\frac{1+1+4+4}{64}=\frac{10}{64}=\frac{5}{32},\\
L_{\text{base}}&=\frac{1/9+1/9+4/9+1/9}{4}
=\frac{1+1+4+1}{36}=\frac{7}{36}.
\end{aligned}
$$

> **Sample note.** Continue picks F after S because the playlist creator often changed speed. Avoid a skip picks S because fewer slow tracks were skipped in six past plays. The table predicted the creator’s next group better than the constant rule on four new pairs. That comparison tells us very little about the effect of a recommendation on a listener.

For a follow-up, invite volunteers to rate a two-track session. Use the final satisfaction rating as a reward. Randomly vary the offered sequence among acceptable options, record which choice was offered in each state and compare average ratings over repeated sessions. Check that participants can skip or leave. A system that keeps a listener from leaving would be a poor way to optimize listening time.

Chapter 3 takes up the next question. Once we have looked at those four new pairs, can we still use them to give an honest final score after changing the model?

<!-- page -->

## Solutions to the ten exercises

### 1. Four jobs at a library

**Late returns use supervised learning.** For each completed loan, compare the return date with the due date. Record 1 for late and 0 for on time. Use the label to check the prediction. The return date belongs in the label-building step. It would be unavailable as an input when the book is first borrowed.

**Grouping books uses unsupervised learning.** One possible feature vector for a book lists its borrowing counts for each month. Choose a measure of similarity, then score how closely the books in each group resemble their representative. No librarian has to supply a group number. Different features or similarity measures may change the shelves.

**Recovering the last title uses self-supervised learning.** Hide the last title, predict it from the earlier titles and compare the guess with the hidden entry. The sequence itself supplies the target. Only readers with at least two entries supply a last title with some earlier context.

**Choosing a sequence of suggestions can use reinforcement learning.** The agent chooses the next suggestion. A reader may borrow it or leave. Suppose the library assigns points for borrowing and for returning to borrow again. The agent can learn which policies produce larger returns. A model that merely predicts whether an already chosen suggestion will be borrowed would instead solve a supervised prediction task.

### 2. Two kinds of correctness

All four predictions exceed the threshold. The four hard decisions are $1,1,1,1$. Only the first and third are correct, giving $2/4=0.5$ of the decisions correct.

With probability $0.6$ the two positive labels each cost $(1-0.6)^2=0.16$. The two negative labels each cost $(0-0.6)^2=0.36$. Therefore

$$
L(0.6)=\frac{2(0.16)+2(0.36)}{4}
=\frac{0.32+0.72}{4}
=\frac{1.04}{4}=0.26.
$$

With two skips in four trials the best constant is $2/4=0.5$. Both possible outcomes now incur loss $0.25$.

$$
L(0.5)=\frac{2(1-0.5)^2+2(0-0.5)^2}{4}
=\frac{0.5+0.5}{4}=0.25.
$$

With our rule of predicting skip at or above the cutoff, all four decisions remain the same. The probability estimate improved under squared loss without changing the number of correct decisions.

<!-- page -->

### 3. Count before training

The number of usable pairs in a playlist of length $L$ is the larger of $L-1$ and zero. The operation $\max$ selects that larger number.

| Length | $\max(L-1,0)$ | Reason |
|--:|--:|:--|
| 0 | 0 | No item can start a pair |
| 1 | 0 | The only item has no successor |
| 2 | 1 | One neighboring pair |
| 4 | 3 | Three neighboring pairs |
| 5 | 4 | Four neighboring pairs |

Adding gives $0+0+1+3+4=8$ valid pairs. The joined sequence has $0+1+2+4+5=12$ items and $12-1=11$ pairs. The excess is $11-8=3$.

There are four nonempty playlists. Joining them creates one false pair at each of their three boundaries. The empty playlist has no endpoint to contribute. Blindly subtracting the number of playlists from the total number of items gives $12-5=7$, one too few. Subtract the number of **nonempty** playlists instead, giving $12-4=8$.

### 4. A quiet context

For workout plays use only the workout counts. For reading plays use only the reading counts. Pooling adds both numerators and both denominators before dividing.

$$
\begin{aligned}
\hat p_{\text{workout}}&=5/6,\\
\hat p_{\text{reading}}&=1/2,\\
\hat p_{\text{pooled}}&=(5+1)/(6+2)=6/8=3/4.
\end{aligned}
$$

An equal average of the two context rates would give $(5/6+1/2)/2=(5/6+3/6)/2=2/3$. That gives the six workout plays the same combined influence as the two reading plays. It answers a different question from the fraction of all plays skipped.

For sleep, both the number of skips and the number of plays are zero. The ratio $0/0$ is undefined. Reporting zero would blur the difference between no skips in many plays and no observations at all.

If a number is required, one temporary choice is the pooled estimate $3/4$. Label it as a fallback and report the sleep count of zero beside it. This assumes the overall rate is a reasonable starting point, an assumption that may fail if people use the app differently at bedtime. Collect sleep observations before claiming a sleep-specific rate.

<!-- page -->

### 5. One round on a number line

The midpoint is $(60+100)/2=80$. The first center wins the tie at 80. The first group is $60,70,80$ and the second group contains only $100$.

$$
\begin{aligned}
J_{\text{before}}&=(60-60)^2+(70-60)^2+(80-60)^2+(100-100)^2\\
&=0+100+400+0=500,\\
c_1&=(60+70+80)/3=210/3=70,\\
c_2&=100/1=100,\\
J_{\text{after}}&=(60-70)^2+(70-70)^2+(80-70)^2+(100-100)^2\\
&=100+0+100+0=200.
\end{aligned}
$$

The new boundary is $(70+100)/2=85$. The first three tracks remain to its left and 100 remains to its right. The next assignment is unchanged. The cost fell by $500-200=300$ squared bpm.

### 6. What follows a calm tag?

The first playlist supplies C to E and E to C. The second supplies C to C and C to E. Use rows for the current tag and columns for the successor, in order C, E. Write $N$ for counts and $\hat P$ for probabilities.

$$
N=\begin{bmatrix}1&2\\1&0\end{bmatrix},
\qquad
\hat P=\begin{bmatrix}
1/(1+2)&2/(1+2)\\1/(1+0)&0/(1+0)
\end{bmatrix}
=\begin{bmatrix}1/3&2/3\\1&0\end{bmatrix}.
$$

The first playlist ends in C. The second starts in C. Joining them inserts one extra C to C transition. Only the top-left count increases, but both probabilities in the first row change because their shared denominator increases.

$$
N_{\text{joined}}=\begin{bmatrix}2&2\\1&0\end{bmatrix},
\qquad
\hat P_{\text{joined}}=\begin{bmatrix}2/4&2/4\\1/1&0/1\end{bmatrix}
=\begin{bmatrix}1/2&1/2\\1&0\end{bmatrix}.
$$

Originally E was the unique most likely successor to C. After joining, the two outcomes tie. A program that chooses the first column on ties would now choose C. The data error has altered the recommendation even though every individual tag in the raw records stayed the same.

<!-- page -->

### 7. A shorter horizon

For each path take the first reward and add $0.4$ times the second reward. The first action determines which second-state reward row to read.

| First | Second | First reward | Second reward | Return |
|:--|:--|--:|--:|:--|
| Familiar | Familiar | 2 | 0 | $2+0.4(0)=2$ |
| Familiar | Discovery | 2 | 1 | $2+0.4(1)=2.4$ |
| Discovery | Familiar | 0 | 4 | $0+0.4(4)=1.6$ |
| Discovery | Discovery | 0 | 2 | $0+0.4(2)=0.8$ |

The highest return is $2.4$ from Familiar followed by Discovery. Discovery first would give up 2 points immediately to gain at most $4-1=3$ extra points later. At $\gamma=0.4$ those extra points are worth $0.4\times3=1.2$ today, less than the 2 points given up. At $\gamma=0.8$ they were worth $0.8\times3=2.4$, enough to justify the wait.

### 8. Two stable answers

**Grouping A.** The left mean is $(60+62)/2=122/2=61$. The right mean is $(67+72+77)/3=216/3=72$. Their midpoint is $(61+72)/2=66.5$. The largest left member, 62, lies below this boundary. The smallest right member, 67, lies above it. No assignment changes.

$$
\begin{aligned}
J_A&=(60-61)^2+(62-61)^2+(67-72)^2+(72-72)^2+(77-72)^2\\
&=1+1+25+0+25=52.
\end{aligned}
$$

**Grouping B.** The left mean is $(60+62+67)/3=189/3=63$. The right mean is $(72+77)/2=149/2=74.5$. The midpoint is $(63+74.5)/2=137.5/2=68.75$. Now 67 is below the boundary and 72 is above it. This grouping also stays fixed.

$$
\begin{aligned}
J_B&=(60-63)^2+(62-63)^2+(67-63)^2\\
&\quad +(72-74.5)^2+(77-74.5)^2\\
&=9+1+16+6.25+6.25=38.5.
\end{aligned}
$$

B has a lower score by $52-38.5=13.5$. This alone proves that stable grouping A cannot be the best possible grouping. We did not need to prove B was the best of every imaginable grouping to disprove the claim.

<!-- page -->

### 8 continued · Check both starts in code

Start the centers at the two proposed pairs of means. In each case, the first assignment reproduces the proposed groups and the next calculation reproduces their means.

```python
# Run after Section 7.2.
tracks = np.array([60, 62, 67, 72, 77], dtype=float)
ca, za, cost_a = cluster_np(tracks, [61, 72])
cb, zb, cost_b = cluster_np(tracks, [63, 74.5])
np.testing.assert_allclose(ca, [61, 72])
np.testing.assert_allclose(cb, [63, 74.5])
assert za.tolist() == [0, 0, 1, 1, 1]
assert zb.tolist() == [0, 0, 0, 1, 1]
np.testing.assert_allclose([cost_a, cost_b], [52, 38.5])
```

If several runs are affordable, start from different centers, keep the same tracks and number of clusters, and compare final scores. Keep the lowest score found and document the starts. Several attempts improve the search without guaranteeing that we found the best possible grouping.

### 9. A misleadingly good test

The three inputs and labels are $((\mathrm C,\mathrm E),1)$, $((\mathrm E,\mathrm C),0)$ and $((\mathrm C,\mathrm C),0)$. Return 1 if the second entry is E and 0 otherwise. The predicted sequence is $1,0,0$. The three squared errors are all zero, so the average is zero.

This rule reads exactly the tag it is supposed to predict. That entry is unavailable when the app has only the current tag. The inputs leak the answer.

After removing the next tag, C has two successors, E once and C once. The fitted probability of E after C is $1/2$. E has one successor, C, so the fitted probability of E after E is $0/1=0$. In the original row order, the predictions are $1/2,0,1/2$.

$$
\begin{aligned}
L&=\frac{(1-1/2)^2+(0-0)^2+(0-1/2)^2}{3}\\
&=\frac{1/4+0+1/4}{3}=\frac{1/2}{3}=\frac16.
\end{aligned}
$$

**Two-sentence response.** The first model scored zero because the test supplied the answer as an input. Only the repaired model can make a prediction from the information available during playback.

To check it on new playlists, reserve complete playlists before generating examples. Fit the table using only the other playlists. Freeze its values, construct pairs within each reserved playlist and score each prediction against its hidden successor. Report the number of scored pairs and how missing contexts were handled.

<!-- page -->

### 10. An uncertain second step

At the second choice the best reward in Tired is 1 and the best reward in Curious is 4. We observe the state before taking that choice, so we can use Discovery in Tired and Familiar in Curious. Call the expected returns for Familiar first and Discovery first $J_F$ and $J_D$.

**Step 1. Average the future outcomes.** Familiar always pays 2 and leads to Tired. Discovery pays 0 and leads to one of two states. Multiply each possible second reward by the probability of reaching its state, add the results, then discount once.

$$
\begin{aligned}
J_F&=2+0.8\times1=2.8,\\
J_D&=0+0.8\big[p\times4+(1-p)\times1\big]\\
&=0.8(4p+1-p)\\
&=0.8(1+3p)=0.8+2.4p.
\end{aligned}
$$

**Step 2. Find the boundary.** Discovery wins strictly when $J_D>J_F$. Subtract $0.8$ from both sides, then divide by the positive number $2.4$.

$$
\begin{aligned}
0.8+2.4p&>2.8\\
2.4p&>2.8-0.8=2\\
p&>2/2.4=20/24=5/6.
\end{aligned}
$$

A probability cannot exceed 1. Thus Discovery wins for $5/6<p\le1$, ties at $5/6$ and loses below $5/6$.

**Step 3. Insert the observed counts.** Eight Curious outcomes out of ten give $\hat p=8/10=0.8$. The estimated Discovery return is

$$
0.8+2.4(0.8)=0.8+1.92=2.72.
$$

Familiar wins by $2.8-2.72=0.08$. With one fewer Curious outcome, $\hat p=7/10=0.7$, giving $0.8+2.4(0.7)=0.8+1.68=2.48$. Familiar still wins. One **more** Curious outcome would instead give $0.8+2.4(0.9)=2.96$, reversing the choice. Ten trials give a fragile recommendation.

**Step 4. Identify what is missing.** A log containing only Familiar first choices never tries the action whose transition probability we want. Every possible $p$ produces the same observed first transition under Familiar. We need evidence from Discovery first choices in comparable starting conditions. In this simulator we can deliberately try Discovery, record the state reached each time and recompute the fraction. In a real product we would also need to consider who is included and whether the experiment is appropriate for those listeners.
