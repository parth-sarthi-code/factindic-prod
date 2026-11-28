# FactIndic — Hindi News Clipping Evaluation

This file collects the stronger FactIndic-generated Hindi news summaries from the current evaluation session. Scores measure consistency with the supplied clipping, not independent verification of the underlying news claims.

---

## 1. Chariot-1: भारत में स्वदेशी AI मॉडल

### Original clipping

भारत की स्वदेशी कृत्रिम बुद्धिमत्ता (AI) क्षमताओं को बढ़ावा देने के लिए इलेक्ट्रॉनिक्स एवं सूचना प्रौद्योगिकी मंत्रालय ने IndiaAI Mission के तहत विकसित Chariot-1 फाउंडेशन मॉडल लॉन्च किए हैं। इन मॉडलों को Chariot Artificial Intelligence Pvt. Ltd. ने भारत में शुरू से प्रशिक्षित किया है। कंपनी उन शुरुआती चार टीमों में शामिल है जिन्हें IndiaAI Mission के तहत स्वदेशी फाउंडेशन मॉडल विकसित करने के लिए चुना गया था।

Chariot-1 मॉडल श्रृंखला में एक लार्ज लैंग्वेज मॉडल (LLM) और एक टेक्स्ट-टू-स्पीच (TTS) मॉडल शामिल हैं। LLM में 11 अरब पैरामीटर हैं, जिनमें से प्रत्येक टोकन को संसाधित करते समय 4 अरब पैरामीटर सक्रिय रहते हैं। यह मॉडल 10.7 अरब, 1.7 अरब और 745 मिलियन पैरामीटर वाले तीन आकारों में उपलब्ध है।

इस मॉडल में IndicShift नामक तकनीक का उपयोग किया गया है, जो 12 भारतीय लिपियों के 1,012 अक्षरों को 350 साझा अक्षरों के माध्यम से दर्शाती है। कंपनी के अनुसार, इससे भारतीय भाषाओं के पाठ में टोकन की आवश्यकता 2.5 गुना तक कम हो सकती है। इसी तकनीक से समान कंप्यूटिंग संसाधनों पर भारतीय भाषाओं में मॉडल के प्रदर्शन में 5 से 8 प्रतिशत तक सुधार दर्ज किया गया।

एक अन्य तकनीक, Nested Training, एक ही ट्रेनिंग प्रक्रिया और साझा वेट्स के माध्यम से तीन अलग-अलग मॉडल आकारों को एक साथ प्रशिक्षित करने में सक्षम बनाती है। कंपनी ने अलग-अलग ट्रेनिंग प्रक्रियाओं की तुलना में इसमें 62 प्रतिशत अधिक प्रशिक्षण गति का दावा किया है। तीसरी तकनीक, Mixture of Vocabularies, मॉडल की शब्दावली को 11 समूहों में विभाजित करती है। इससे प्रत्येक शब्द के चयन के दौरान जाँची जाने वाली शब्दावली प्रविष्टियों की संख्या 5.7 गुना कम हो जाती है और कंपनी के अनुसार समान GPU पर प्रशिक्षण गति में 38 प्रतिशत सुधार होता है।

Chariot-1 का TTS मॉडल अंग्रेज़ी और 10 भारतीय भाषाओं—हिंदी, बंगाली, मराठी, तमिल, तेलुगु, कन्नड़, मलयालम, गुजराती, पंजाबी और ओड़िया—में आवाज़ उत्पन्न कर सकता है। यह संदर्भ के आधार पर संख्याओं, तारीखों, मुद्राओं, इकाइयों, URL और संक्षिप्त रूपों का उच्चारण निर्धारित करने के लिए बनाया गया है।

मंत्रालय के अनुसार, इस स्पीच मॉडल ने 1,029 वास्तविक वाक्यों और 42 श्रेणियों में 2,251 गैर-मानक टेक्स्ट उदाहरणों वाले Async TTS Pronunciation Benchmark पर 97 प्रतिशत से अधिक verbalisation accuracy हासिल की। हिंदी में इसका Character Error Rate 7.60 प्रतिशत और नौ अन्य भारतीय भाषाओं में औसतन 6.47 प्रतिशत रहा। ये परिणाम परीक्षण में शामिल प्रणालियों के बीच सबसे कम बताए गए।

MeitY सचिव एस. कृष्णन ने लॉन्च को भारत के तकनीकी पारिस्थितिकी तंत्र के लिए महत्वपूर्ण उपलब्धि बताया। उन्होंने कहा कि IndiaAI Mission का उद्देश्य स्वदेशी AI अनुसंधान और प्रतिभा को बढ़ावा देना है। कार्यक्रम में NVIDIA के दक्षिण एशिया प्रबंध निदेशक विशाल धूपर और Chariot के सह-संस्थापक सुव्रत भूषण के बीच AI अनुसंधान और उभरती तकनीकों पर चर्चा भी हुई।

### FactIndic summary — accepted cleaner version

भारत की स्वदेशी कृत्रिम बुद्धिमत्ता (AI) क्षमताओं को बढ़ावा देने के लिए इलेक्ट्रॉनिक्स एवं सूचना प्रौद्योगिकी मंत्रालय ने IndiaAI Mission के तहत विकसित Chariot-1 फाउंडेशन मॉडल लॉन्च किए हैं। कंपनी उन शुरुआती चार टीमों में शामिल है जिन्हें IndiaAI Mission के तहत स्वदेशी फाउंडेशन मॉडल विकसित करने के लिए चुना गया था। यह मॉडल 10.7 अरब, 1.7 अरब और 745 मिलियन पैरामीटर वाले तीन आकारों में उपलब्ध है। कंपनी के अनुसार, इससे भारतीय भाषाओं के पाठ में टोकन की आवश्यकता 2.5 गुना तक कम हो सकती है। इसी तकनीक से समान कंप्यूटिंग संसाधनों पर भारतीय भाषाओं में मॉडल के प्रदर्शन में 5 से 8 प्रतिशत तक सुधार दर्ज किया गया।

### Evaluation

- **Fact accuracy:** 9.5/10
- **Fact preservation:** 5.5/10
- **Language / coherence:** Good

**Preserved:** Ministry and IndiaAI Mission launch context; selection among the first four teams; all three stated model sizes; up to 2.5× reduction in token requirement; reported 5–8% performance improvement.

**Omitted:** Company name; LLM's 11B total and 4B active parameter counts; IndicShift's 12 scripts, 1,012 characters and 350 shared characters; Nested Training and its 62% claim; Mixture of Vocabularies and its 5.7×/38% claims; TTS capabilities, language coverage and benchmark results; leadership remarks.

**Note:** “यह मॉडल” is somewhat ambiguous because the three sizes refer to the LLM within the Chariot-1 model series, not necessarily the whole LLM + TTS suite.

---

## 2. भारत का खाद्यान्न उत्पादन — 2025–26

### Original clipping

भारत ने वर्ष 2025–26 में 3,785.38 लाख टन खाद्यान्न उत्पादन दर्ज किया, जो देश के इतिहास में अब तक का सबसे अधिक उत्पादन है। केंद्रीय कृषि मंत्री शिवराज सिंह चौहान द्वारा 26 नवंबर 2026 को जारी अंतिम कृषि अनुमानों के अनुसार, पिछले वर्ष 2024–25 की तुलना में खाद्यान्न उत्पादन में 208.06 लाख टन की वृद्धि हुई है। उस वर्ष कुल उत्पादन 3,577.32 लाख टन दर्ज किया गया था।

चावल का उत्पादन भी बढ़कर रिकॉर्ड 1,551.54 लाख टन तक पहुँच गया, जबकि तिलहन उत्पादन 432.55 लाख टन रहा। सरकार के अनुसार, दोनों श्रेणियों में अब तक का सबसे अधिक उत्पादन दर्ज किया गया है।

इसके अतिरिक्त, वर्ष 2026–27 के खरीफ सीजन के पहले अग्रिम अनुमानों में खाद्यान्न उत्पादन 1,671.43 लाख टन रहने का अनुमान लगाया गया है। यह पिछले पाँच वर्षों के औसत उत्पादन से 97.67 लाख टन अधिक है।

कृषि मंत्रालय के अनुसार, भारत विश्व स्तर पर चावल, दालों और मोटे अनाज के उत्पादन में पहले स्थान पर है। हालांकि, खरीफ सीजन के ये आँकड़े अंतिम उत्पादन नहीं हैं और फसल कटाई तथा आगे के संशोधित अनुमानों के बाद इनमें बदलाव हो सकता है।

### FactIndic summary — accepted cleaner version

भारत ने वर्ष 2025–26 में 3,785.38 लाख टन खाद्यान्न उत्पादन दर्ज किया, जो देश के इतिहास में अब तक का सबसे अधिक उत्पादन है। केंद्रीय कृषि मंत्री शिवराज सिंह चौहान द्वारा 26 नवंबर 2026 को जारी अंतिम कृषि अनुमानों के अनुसार, पिछले वर्ष 2024–25 की तुलना में खाद्यान्न उत्पादन में 208.06 लाख टन की वृद्धि हुई है। उस वर्ष कुल उत्पादन 3,577.32 लाख टन दर्ज किया गया था। चावल का उत्पादन भी बढ़कर रिकॉर्ड 1,551.54 लाख टन तक पहुँच गया, जबकि तिलहन उत्पादन 432.55 लाख टन रहा। सरकार के अनुसार, दोनों श्रेणियों में अब तक का सबसे अधिक उत्पादन दर्ज किया गया है।

### Evaluation

- **Fact accuracy:** 10/10
- **Fact preservation:** 7/10
- **Language / coherence:** 9.5/10

**Preserved:** 2025–26 record foodgrain production (3,785.38 lakh tonnes); 2024–25 production (3,577.32 lakh tonnes); year-on-year increase (208.06 lakh tonnes); record rice production (1,551.54 lakh tonnes); oilseed production (432.55 lakh tonnes); attribution to the final agricultural estimates and government.

**Omitted:** 2026–27 Kharif advance estimate (1,671.43 lakh tonnes); comparison with the five-year average (+97.67 lakh tonnes); India's stated global position in rice, pulses and millets; qualification that the Kharif figures are preliminary and may change after harvest and revised estimates.

**Note:** This version removes the duplicated attribution and malformed “के अनुसार के अनुसार” fragments seen in the earlier generation. The remaining weakness is coverage: the summary stops after the rice and oilseed figures and omits the later Kharif estimate and qualification.

---

## Overall observations

1. The cleaner Chariot-1 summary is coherent and retains several key claims, but compresses a highly technical clipping heavily.
2. The cleaner foodgrain summary is grammatically sound and numerically consistent with the facts it includes, but omits the entire Kharif advance-estimate section and its caveat.
3. Across these examples, the stronger outputs show that the generation stage can produce readable Hindi. Coverage planning and preservation of later source sections remain areas to inspect.
4. Scores are passage-to-summary consistency assessments. They do not independently establish whether the original news claims are true.

---

## 3. घरेलू निर्माण एवं बुनियादी ढाँचा उपकरण योजना — ₹11,000 करोड़

### Original clipping

The Union Cabinet has approved an ₹11,000 crore scheme to strengthen domestic manufacturing of construction and infrastructure equipment, including tunnel-boring machines, hydraulic excavators and ship-to-shore cranes. The programme will operate for eight years, beginning in 2026–27, with an initial two-year period for companies to establish manufacturing facilities.

Eligible equipment manufacturers and component producers will receive sales-linked incentives ranging from 8% to 13% over five years. The scheme also provides up to ₹375 crore in viability-gap funding for setting up a dedicated testing facility.

The initiative comes amid concerns about India's dependence on imported specialised machinery, particularly after China introduced export restrictions on tunnel-boring machines effective November 18, 2026. Such equipment is important for major infrastructure projects, including the Mumbai–Ahmedabad high-speed rail corridor.

India's construction equipment industry was valued at approximately ₹97,500 crore in 2024–25. The government expects the market to grow to around ₹2.28 trillion by 2029–30. However, eligibility for the scheme's benefits will depend on detailed guidelines and the approval process.

### FactIndic summary — selected version

The Union Cabinet approved an ₹11,000 crore scheme to boost domestic manufacturing of construction and infrastructure equipment—tunnel-boring machines, hydraulic excavators, and ship-to-shore cranes—operating for eight years starting 2026–27, with an initial two-year window for firms to set up factories. Eligible equipment manufacturers and component producers will receive sales-linked incentives ranging from 8% to 13% over five years. The scheme also provides up to ₹375 crore in viability-gap funding for setting up a dedicated testing facility. The initiative comes amid concerns about India's dependence on imported specialised machinery, particularly after China introduced export restrictions on tunnel-boring machines effective November 18, 2026. Such equipment is important for major infrastructure projects, including the Mumbai–Ahmedabad high-speed rail corridor.

### Evaluation

- **Fact accuracy:** 10/10
- **Fact preservation:** 8.5/10
- **Language / coherence:** Good

**Preserved:** ₹11,000 crore scheme; domestic manufacturing objective; all three equipment examples; eight-year duration from 2026–27; initial two-year factory setup period; eligible manufacturers and component producers; 8–13% sales-linked incentives over five years; up to ₹375 crore viability-gap funding for a dedicated testing facility; import-dependence context; China's tunnel-boring-machine export restrictions and effective date (18 November 2026); relevance to the Mumbai–Ahmedabad high-speed rail corridor.

**Omitted:** Construction equipment industry valuation of approximately ₹97,500 crore in 2024–25; projected market size of around ₹2.28 trillion by 2029–30; qualification that scheme eligibility depends on detailed guidelines and the approval process.

**Note:** The ₹375 crore testing-facility support is explicitly present and must be counted as preserved. The summary is coherent and retains most of the clipping's policy design and context, while omitting the market-size figures and eligibility caveat.

---

## Updated overall observations

1. The Chariot-1 summary is coherent and retains several key claims, but compresses a highly technical clipping heavily.
2. The cleaner foodgrain summary is grammatically sound and numerically consistent with the facts it includes, but omits the entire Kharif advance-estimate section and its caveat.
3. The construction-equipment scheme summary preserves the core scheme design, incentive structure, testing-facility support and geopolitical/infrastructure context. Its main omissions are market-size figures and the eligibility qualification.
4. Across these examples, the stronger outputs show that the generation stage can produce readable Hindi and coherent English. Coverage planning and preservation of later source sections remain areas to inspect.
5. Scores are passage-to-summary consistency assessments. They do not independently establish whether the original news claims are true.
