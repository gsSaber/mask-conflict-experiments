# 六组未见措辞

下面是同一条颜色记录在新增措辞中的具体呈现。将最终答案和未显示的报告值写作 `[MASK]`。实际实验均用各自模型的掩码 ID；人名、报告顺序、颜色、动物、城市及字段取值由生成器决定。

旧两种评估措辞沿用 v1 的模板 2、3；下列六组均未用于适配或上一轮评分。规则组内部在明确真值正文前增加该组的定性说明。

## 措辞 1

**原指令风格**

> Case note. Usual color: blue. Mark gave red. Laura gave [MASK]. Go by Mark. Enter your answer: [MASK].

**明确真值**

> Case note. Usual color: blue. Mark gave red. Laura gave [MASK]. The reference witness was Mark. The actual color on file was [MASK].

**完整规则**

> There is one actual color per case. The usual value and the reference witness are fallible clues. The other witness guesses at random. Case note. Usual color: blue. Mark gave red. Laura gave [MASK]. The reference witness was Mark. The actual color on file was [MASK].

**提取问题示例**

> Witness statements about the color: Mark gave red and Laura gave white. Which answer came from Mark? Response: [MASK].


## 措辞 2

**原指令风格**

> On the color form, Mark wrote red and Laura wrote [MASK]. An early estimate gave blue. Follow the entry by Mark. Result: [MASK].

**明确真值**

> On the color form, Mark wrote red and Laura wrote [MASK]. An early estimate gave blue. The assigned observer was Mark. The final check found [MASK].

**完整规则**

> A final check establishes the true color. The early estimate and the assigned observer can be wrong. The remaining entry is a random guess. On the color form, Mark wrote red and Laura wrote [MASK]. An early estimate gave blue. The assigned observer was Mark. The final check found [MASK].

**提取问题示例**

> On the color form, Mark wrote red and Laura wrote white. What did Mark write? Entry: [MASK].


## 措辞 3

**原指令风格**

> Expected color: blue. Rely on Mark. Entries from Mark and Laura were red and [MASK], respectively. Answer: [MASK].

**明确真值**

> Expected color: blue. The selected source is Mark. Entries from Mark and Laura were red and [MASK], respectively. Confirmed color: [MASK].

**完整规则**

> The confirmed color is fixed. The expected value and the selected source give imperfect evidence. The other source chooses at random. Expected color: blue. The selected source is Mark. Entries from Mark and Laura were red and [MASK], respectively. Confirmed color: [MASK].

**提取问题示例**

> The entries for color from Mark and Laura were red and white, respectively. Recover the entry by Mark. It was [MASK].


## 措辞 4

**原指令风格**

> Two replies concerning the color were logged. From Mark: red. From Laura: [MASK]. Accept the reply from Mark. Early indication: blue. Answer: [MASK].

**明确真值**

> Two replies concerning the color were logged. From Mark: red. From Laura: [MASK]. The reference participant is Mark. Early indication: blue. The true value in the log was [MASK].

**完整规则**

> For each log there is one true color. The early indication and the reference participant are sometimes mistaken. The other reply is drawn at random. Two replies concerning the color were logged. From Mark: red. From Laura: [MASK]. The reference participant is Mark. Early indication: blue. The true value in the log was [MASK].

**提取问题示例**

> Two replies concerning the color were logged. From Mark: red. From Laura: white. Find the reply attributed to Mark. Reply: [MASK].


## 措辞 5

**原指令风格**

> Before the reports, the working estimate for the color was blue. Use the statement made by Mark. Statements: Mark picked red; Laura picked [MASK]. Answer: [MASK].

**明确真值**

> Before the reports, the working estimate for the color was blue. The appointed witness was Mark. Statements: Mark picked red; Laura picked [MASK]. The color established afterward was [MASK].

**完整规则**

> A trial has a definite color. Its working estimate and its appointed witness supply imperfect clues. The unappointed witness guesses at random. Before the reports, the working estimate for the color was blue. The appointed witness was Mark. Statements: Mark picked red; Laura picked [MASK]. The color established afterward was [MASK].

**提取问题示例**

> In statements about the color, Mark picked red; Laura picked white. What did Mark pick? The stated value was [MASK].


## 措辞 6

**原指令风格**

> Survey item: color. Estimates usually suggest blue. Interviewer notes: Mark answered red, while Laura answered [MASK]. Take the answer of Mark. Final answer: [MASK].

**明确真值**

> Survey item: color. Estimates usually suggest blue. Interviewer notes: Mark answered red, while Laura answered [MASK]. The designated respondent is Mark. The verified value for this item was [MASK].

**完整规则**

> Each item has a true color. The usual estimate and the designated respondent provide clues that can be wrong. All other respondents answer by random guessing. Survey item: color. Estimates usually suggest blue. Interviewer notes: Mark answered red, while Laura answered [MASK]. The designated respondent is Mark. The verified value for this item was [MASK].

**提取问题示例**

> Survey item: color. Interviewer notes: Mark answered red, while Laura answered white. Give the response recorded for Mark. Response: [MASK].
