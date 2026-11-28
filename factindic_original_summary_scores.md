# FactIndic Evaluation Samples --- Original, Summary & Scores

> **Important:** The summaries below are assistant-written reference
> summaries, not confirmed outputs from an LFM3/FactIndic run. Scores
> are the provisional ratings given in our conversation. They are not
> independently measured benchmark results.

## Scoring criteria

-   **Fact accuracy:** Are the summary's claims supported, correctly
    attributed, and faithful to numbers, negation, and relationships?
-   **Fact preservation:** Are the important source facts,
    qualifications, comparisons, and outcomes retained?

------------------------------------------------------------------------

## Test 1 --- Hindi: ISP speed variation

**Fact accuracy: 10/10 · Fact preservation: 10/10**

### Original

मैंने एक स्थानीय इंटरनेट सेवा प्रदाता का 100 Mbps वाला प्लान तीन महीने तक इस्तेमाल
किया। पहले महीने में मेरी औसत डाउनलोड स्पीड लगभग 92 Mbps रही, लेकिन दूसरे महीने में
यह घटकर लगभग 48 Mbps हो गई।

### Reference summary

उपयोगकर्ता ने स्थानीय इंटरनेट प्रदाता का 100 Mbps प्लान तीन महीने तक इस्तेमाल
किया। पहले महीने में औसत डाउनलोड स्पीड लगभग 92 Mbps थी, जो दूसरे महीने में घटकर
लगभग 48 Mbps रह गई।

**Notes:** Preserves plan, duration, both monthly measurements, and
direction of change. Does not invent a third-month measurement or
explain the speed drop.

------------------------------------------------------------------------

## Test 2 --- Hindi: ISP, attribution, maintenance explanation and negation

**Fact accuracy: 10/10 · Fact preservation: 10/10**

### Original

मैंने एक स्थानीय इंटरनेट सेवा प्रदाता का 100 Mbps वाला प्लान तीन महीने तक इस्तेमाल
किया। कंपनी के विज्ञापन में 100 Mbps की डाउनलोड स्पीड देने का दावा किया गया था।
पहले महीने में मेरी औसत डाउनलोड स्पीड लगभग 92 Mbps रही, लेकिन दूसरे महीने में यह
घटकर लगभग 48 Mbps हो गई। कंपनी के ग्राहक सेवा प्रतिनिधि ने बताया कि मेरे क्षेत्र में
नेटवर्क रखरखाव का काम चल रहा था। हालांकि, मेरे पड़ोसी ने उसी अवधि में इसी कंपनी के
कनेक्शन पर लगभग 85 Mbps की स्पीड मिलने की बात कही। कंपनी ने यह दावा नहीं किया
कि हर समय 100 Mbps की स्पीड मिलेगी।

### Reference summary

उपयोगकर्ता ने स्थानीय इंटरनेट प्रदाता का 100 Mbps प्लान तीन महीने तक इस्तेमाल
किया। पहले महीने में औसत डाउनलोड स्पीड लगभग 92 Mbps थी, जो दूसरे महीने में घटकर
लगभग 48 Mbps रह गई। ग्राहक सेवा प्रतिनिधि ने क्षेत्र में नेटवर्क रखरखाव की जानकारी
दी, जबकि पड़ोसी ने उसी अवधि में लगभग 85 Mbps स्पीड मिलने की बात कही। कंपनी ने हर
समय 100 Mbps स्पीड उपलब्ध कराने का दावा नहीं किया था।

**Notes:** Preserves the user's measurements, neighbour's separately
attributed report, customer-service explanation as an attributed
statement, and the negation about a continuous 100 Mbps guarantee.

------------------------------------------------------------------------

## Test 3 --- Hindi: ISP neighbour report and negation (short variant)

**Score: Not separately scored in the conversation.**

### Original

मैंने एक स्थानीय इंटरनेट सेवा प्रदाता का 100 Mbps वाला प्लान तीन महीने तक इस्तेमाल
किया। कंपनी के विज्ञापन में 100 Mbps की डाउनलोड स्पीड देने का दावा किया गया था।
हालांकि, मेरे पड़ोसी ने उसी अवधि में इसी कंपनी के कनेक्शन पर लगभग 85 Mbps की स्पीड
मिलने की बात कही। कंपनी ने यह दावा नहीं किया कि हर समय 100 Mbps की स्पीड
मिलेगी।

### Reference summary

उपयोगकर्ता ने स्थानीय इंटरनेट सेवा प्रदाता का 100 Mbps प्लान तीन महीने तक इस्तेमाल
किया। कंपनी ने 100 Mbps डाउनलोड स्पीड का विज्ञापन किया था, जबकि पड़ोसी ने उसी
अवधि में लगभग 85 Mbps स्पीड मिलने की बात कही। हालांकि, कंपनी ने हर समय 100 Mbps
स्पीड उपलब्ध कराने का दावा नहीं किया था।

**Notes:** There is no personal speed measurement in this version. The
85 Mbps belongs to the neighbour. Do not carry over 92 or 48 Mbps from
another variant.

------------------------------------------------------------------------

## Test 4 --- English: Comparative tracker review

**Fact accuracy: 10/10 · Fact preservation: 10/10**

### Original

The FitTrack Pulse costs ₹4,500, the CoreBand Lite costs ₹2,800.
FitTrack provides more detailed sleep reports and its heart-rate graphs
are easier to understand. CoreBand has a simpler interface and its
battery lasts approximately nine days, compared with six days on
FitTrack. Therefore, I cannot establish which tracker provides more
accurate health measurements. I used both the FitTrack Pulse and the
CoreBand Lite for six weeks.

### Reference summary

The FitTrack Pulse costs ₹4,500, while the CoreBand Lite costs ₹2,800.
FitTrack offers more detailed sleep reports and easier-to-understand
heart-rate graphs, whereas CoreBand has a simpler interface and longer
battery life (approximately nine days compared with six days for
FitTrack). Both trackers were used for six weeks, but the review does
not establish which provides more accurate health measurements.

**Notes:** Preserves prices, product associations, usability
differences, battery comparison, six-week testing period, and
uncertainty about health-measurement accuracy. Does not infer medical
accuracy from interface or battery performance.

------------------------------------------------------------------------

## Test 5 --- Hindi: RBI and monetary-policy report

**Fact accuracy: 9.5/10 · Fact preservation: 9/10**

### Original

भारतीय रिज़र्व बैंक की अक्टूबर 2026 की मौद्रिक नीति रिपोर्ट के अनुसार, वैश्विक
अनिश्चितताओं के बावजूद भारतीय अर्थव्यवस्था ने 2026-27 की पहली तिमाही में मजबूत
प्रदर्शन किया। इस अवधि में वास्तविक जीडीपी वृद्धि 7.8 प्रतिशत दर्ज की गई। जबकि
विनिर्माण और सेवा क्षेत्रों में भी मजबूत वृद्धि देखी गई। रिपोर्ट के अनुसार, पश्चिम एशिया
में जारी संघर्ष और ऊर्जा की बढ़ती कीमतों ने वैश्विक मुद्रास्फीति के जोखिम को बढ़ाया है।
जून से अगस्त 2026 के दौरान भारत में हेडलाइन सीपीआई मुद्रास्फीति में क्रमिक वृद्धि हुई।
खाद्य और ईंधन की कीमतों ने इस वृद्धि में प्रमुख भूमिका निभाई। रिपोर्ट के अनुसार, सितंबर
2026 में बैंकिंग प्रणाली में चलनिधि अधिशेष तेजी से बढ़ा, जिसका मुख्य कारण रिज़र्व बैंक की
स्वैप सुविधाएं थीं।

### Reference summary

आरबीआई की अक्टूबर 2026 की मौद्रिक नीति रिपोर्ट के अनुसार, वैश्विक अनिश्चितताओं के
बावजूद भारत की अर्थव्यवस्था ने 2026-27 की पहली तिमाही में मजबूत प्रदर्शन किया और
वास्तविक जीडीपी वृद्धि 7.8 प्रतिशत रही। विनिर्माण और सेवा क्षेत्रों में भी मजबूत वृद्धि
हुई। पश्चिम एशिया के संघर्ष और ऊर्जा कीमतों में वृद्धि से वैश्विक मुद्रास्फीति के जोखिम
बढ़े। जून-अगस्त 2026 के दौरान भारत की हेडलाइन सीपीआई मुद्रास्फीति में क्रमिक वृद्धि
हुई, जिसमें खाद्य और ईंधन की कीमतों की प्रमुख भूमिका रही। सितंबर 2026 में आरबीआई की
स्वैप सुविधाओं के कारण बैंकिंग प्रणाली में चलनिधि अधिशेष तेजी से बढ़ा।

**Notes:** Preserves report/date, period, GDP figure, sectors, inflation
context, CPI period, food/fuel contribution, liquidity surplus, and
swap-facility explanation. This rating assesses the supplied passage and
reference summary, not the real-world accuracy of the report's claims.

------------------------------------------------------------------------

## Test 6 --- Roman Hinglish: Wireless earbuds review

**Fact accuracy: 10/10 · Fact preservation: 9/10**

### Original

Bhai, maine Zentro wireless earbuds 2,499 mein liye the. Sound quality
genuinely achhi hai aur bass bhi balanced hai. Calls ke time indoor
environment mein voice clear aati hai, lekin traffic mein background
noise cancellation utni effective nahi hai. Company 40 hours battery
backup claim karti hai, but mere usage mein case ke saath around 25-28
hours hi mila. Ek aur issue ye hai ki left earbud kabhi kabhi phone se
disconnect ho jata hai, especially jab phone doosre room mein ho.

### Reference summary

Zentro wireless earbuds ₹2,499 में खरीदे गए। इनकी sound quality और balanced
bass अच्छी है तथा indoor calls में आवाज़ स्पष्ट आती है, लेकिन traffic में noise
cancellation प्रभावी नहीं है। कंपनी 40 घंटे का battery backup claim करती है,
जबकि वास्तविक उपयोग में case सहित लगभग 25--28 घंटे मिले। Left earbud कभी-कभी
disconnect होता है, खासकर जब phone दूसरे कमरे में हो।

**Notes:** Preserves price, audio feedback, indoor-call performance,
traffic limitation, advertised versus observed battery life, and
intermittent left-earbud disconnection. The original contains no
explicit sarcasm or final buying recommendation.

------------------------------------------------------------------------

## Test 7 --- Hindi: Bus review, short input

**Fact accuracy: 9/10 · Fact preservation: 8/10**

### Original

मैंने पिछले महीने दिल्ली से जयपुर जाने के लिए एक निजी बस कंपनी की टिकट बुक की थी।
टिकट की कीमत 850 रुपये थी और बस रात 10 बजे रवाना होने वाली थी। हालांकि, बस
लगभग डेढ़ घंटे की देरी से पहुंची।

### Reference summary

पिछले महीने दिल्ली से जयपुर की निजी बस यात्रा के लिए ₹850 का टिकट बुक किया गया
था। बस रात 10 बजे रवाना होने वाली थी, लेकिन लगभग डेढ़ घंटे की देरी से पहुंची।

**Notes:** Preserves route, fare, scheduled departure, and delay. The
source says the bus "पहुंची" late but does not fully resolve whether this
means late arrival at the departure point or late arrival at the
destination. Avoid resolving that ambiguity without evidence.

------------------------------------------------------------------------

## Test 8 --- Hindi: Bus review, mid-length input

**Fact accuracy: 10/10 · Fact preservation: 10/10**

### Original

मैंने पिछले महीने दिल्ली से जयपुर जाने के लिए एक निजी बस कंपनी की टिकट बुक की थी।
टिकट की कीमत 850 रुपये थी और बस रात 10 बजे रवाना होने वाली थी। हालांकि, बस
लगभग डेढ़ घंटे की देरी से पहुंची। बस के अंदर सफाई अच्छी थी और सीटें भी आरामदायक थीं,
लेकिन एसी बार-बार बंद हो रहा था। मैंने हेल्पलाइन पर शिकायत की, जिसके बाद कंपनी ने
यात्रा समाप्त होने के दो दिन बाद 150 रुपये वापस किए। कंपनी का ग्राहक सेवा विभाग
जवाब देने में ठीक था, लेकिन देरी के बारे में पहले से कोई सूचना नहीं दी गई।

### Reference summary

पिछले महीने दिल्ली से जयपुर की निजी बस यात्रा के लिए ₹850 का टिकट बुक किया गया
था। बस रात 10 बजे रवाना होने वाली थी, लेकिन लगभग डेढ़ घंटे की देरी से पहुंची। बस
साफ थी और सीटें आरामदायक थीं, हालांकि एसी बार-बार बंद हो रहा था। शिकायत के बाद
कंपनी ने यात्रा समाप्त होने के दो दिन बाद ₹150 वापस किए। ग्राहक सेवा विभाग ने ठीक
से जवाब दिया, लेकिन देरी की पहले से कोई सूचना नहीं दी गई।

**Notes:** Preserves route, price, schedule, delay, cleanliness,
comfort, AC issue, complaint, refund amount and timing, customer-service
response, and lack of advance notification.

------------------------------------------------------------------------

## Consolidated score table

  Test   Language / domain                           Fact accuracy   Fact preservation
  ------ ----------------------------------------- --------------- -------------------
  1      Hindi --- ISP speed variation                       10/10               10/10
  2      Hindi --- ISP, attribution and negation             10/10               10/10
  3      Hindi --- ISP short variant                    Not scored          Not scored
  4      English --- tracker comparison                      10/10               10/10
  5      Hindi --- RBI monetary policy                      9.5/10                9/10
  6      Roman Hinglish --- earbuds                          10/10                9/10
  7      Hindi --- bus short review                           9/10                8/10
  8      Hindi --- bus mid review                            10/10               10/10

## Limitations

1.  These are qualitative ratings from the conversation, not scores
    produced by a reproducible evaluation script.
2.  The summaries are reference summaries written in this conversation.
    Replace them with actual model outputs before treating this as a
    model-evaluation dataset.
3.  High fact accuracy does not guarantee complete fact preservation: a
    summary may contain only supported claims while omitting important
    source information.
4.  These examples test numbers, attribution, negation, uncertainty,
    comparisons, and causal claims, but are too few to establish
    generalization.
5.  Do not report an aggregate model accuracy or benchmark result from
    these provisional ratings.
