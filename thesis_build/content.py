TITLE_EN = "Representational Drift across Models and Regions in the Human Visual Cortex"
TITLE_HE = "סחיפה ייצוגית בין מודלים ובין אזורים בקליפת הראייה של האדם"
NAME_EN, NAME_HE = "Amit Yelin", "עמית ילין"
UNIT_EN = ("the Interdisciplinary Studies Unit, The Leslie and Susan Gonda (Goldschmied) "
           "Multidisciplinary Brain Research Center")
UNIT_HE = "ביחידה ללימודים בין-תחומיים, המרכז הרב-תחומי לחקר המוח ע\"ש לסלי וסוזן גונדה (גולדשמיד)"
SUP_EN, SUP_HE = "Dr. Zvi N. Roth", "ד\"ר צבי רוט"
PLACE_EN, PLACE_HE = "Ramat Gan 2026", "רמת גן תשפ\"ז"

ABSTRACT_EN = [
"Neural responses to the same stimulus change over days to months, a phenomenon known as representational drift. In human primary visual cortex (V1), drift has been shown with an encoding model of low-level image features (Roth and Merriam, 2023), but it is not known whether it extends to higher visual areas, at which levels of description it appears, and whether it depends on the features used to model the responses. Here, we used 7T fMRI data from the Natural Scenes Dataset, in which eight participants viewed thousands of natural images over about a year, to measure drift across 30 sessions in V1, V2, V3 and hV4. For each session, we fitted two encoding models: a steerable-pyramid model of local orientation and spatial-frequency energy (18 predictors), and a texture-statistics model that adds higher-order image statistics (58 predictors). We then measured how the models of different sessions generalize as a function of the time between them, at three levels: single voxels, population responses and representational geometry.",
"Single-voxel prediction accuracy declined with the time between sessions in all four areas under both models, and population responses to the same images drifted likewise. Removing each voxel's mean response within each session abolished both effects, indicating that drift was dominated by voxel-specific shifts in baseline response. The rank order of the dissimilarities between stimuli was nearly preserved, whereas their values drifted, mostly because the overall scale of the distances declined together with session quality. Differences in drift between areas were small, and the pattern of drift was the same under both feature spaces. Thus, representational drift is present throughout early and intermediate human visual cortex, and it lies mainly in the response levels of individual voxels rather than in the relational structure of the representation.",
]

ABSTRACT_HE = [
"התגובות העצביות לאותו גירוי משתנות לאורך ימים, שבועות וחודשים, גם כשהגירוי וההתנהגות נשארים קבועים. תופעה זו נקראת סחיפה ייצוגית (representational drift). בקליפת הראייה הראשונית של האדם (V1) הודגמה סחיפה כזו באמצעות מודל קידוד של מאפייני תמונה בסיסיים (Roth & Merriam, 2023). עם זאת, לא ידוע אם הסחיפה קיימת גם באזורי ראייה גבוהים יותר, באיזו רמת תיאור היא מופיעה, והאם היא תלויה במאפיינים שבהם משתמשים כדי לתאר את התגובות.",
"בעבודה זו השתמשנו בנתוני fMRI בשדה 7 טסלה מתוך Natural Scenes Dataset (NSD), שבו שמונה נבדקים צפו באלפי תמונות טבעיות לאורך כשנה, ומדדנו סחיפה לאורך 30 סשנים באזורים V1, V2, V3 ו-hV4. לכל סשן התאמנו שני מודלי קידוד: מודל פירמידה מכוונת (steerable pyramid), המתאר את אנרגיית האוריינטציה והתדירות המרחבית המקומית (18 מנבאים), ומודל סטטיסטיקות טקסטורה, המוסיף סטטיסטיקות תמונה מסדר גבוה (58 מנבאים). לאחר מכן בדקנו כיצד המודלים של סשנים שונים מכלילים זה לזה כפונקציה של הזמן שעבר ביניהם, בשלוש רמות: וקסלים בודדים, תגובות אוכלוסייה וגאומטריה ייצוגית (RDM).",
"דיוק הניבוי של וקסלים בודדים ירד ככל שגדל המרחק בזמן בין סשן האימון לסשן הבדיקה, בכל ארבעת האזורים ובשני המודלים, וגם תגובות האוכלוסייה לאותן תמונות השתנו באופן דומה. הסרת ממוצע התגובה של כל וקסל בכל סשן ביטלה את שתי ההשפעות, כלומר הסחיפה נבעה בעיקר משינויים ברמת הבסיס של התגובה, שונים מווקסל לווקסל. סדר הדרגות של המרחקים בין הגירויים נשמר כמעט לחלוטין, ואילו ערכי המרחקים השתנו, בעיקר משום שהגודל הכולל של המרחקים ירד יחד עם איכות הסשן. ההבדלים בעוצמת הסחיפה בין האזורים היו קטנים, ודפוס הסחיפה היה זהה בשני מרחבי המאפיינים.",
"ממצאים אלה מראים שסחיפה ייצוגית קיימת לאורך קליפת הראייה המוקדמת והבינונית של האדם, ושהיא נמצאת בעיקר ברמות התגובה של וקסלים בודדים ולא במבנה היחסים בין הייצוגים.",
]

ABBREV = [
("BOLD", "Blood-oxygen-level-dependent"), ("cvR²", "Cross-validated coefficient of determination"),
("FDR", "False discovery rate"), ("fMRI", "Functional magnetic resonance imaging"),
("GLM", "General linear model"), ("hV4", "Human visual area 4"),
("NSD", "Natural Scenes Dataset"), ("OLS", "Ordinary least squares"),
("PCA", "Principal component analysis"), ("pRF", "Population receptive field"),
("RDM", "Representational dissimilarity matrix"), ("RMSE", "Root-mean-square error"),
("ROI", "Region of interest"), ("RSA", "Representational similarity analysis"),
("SEM", "Standard error of the mean"), ("SF", "Spatial frequency"),
("SP", "Steerable pyramid (model)"), ("TS", "Texture statistics (model)"),
("V1, V2, V3", "Primary, secondary and third visual areas"),
]

REFERENCES = [
"Allen, E. J., St-Yves, G., Wu, Y., Breedlove, J. L., Prince, J. S., Dowdle, L. T., Nau, M., Caron, B., Pestilli, F., Charest, I., Hutchinson, J. B., Naselaris, T., & Kay, K. (2022). A massive 7T fMRI dataset to bridge cognitive neuroscience and artificial intelligence. |Nature Neuroscience, 25|(1), 116–126. https://doi.org/10.1038/s41593-021-00962-x",
"Deitch, D., Rubin, A., & Ziv, Y. (2021). Representational drift in the mouse visual cortex. |Current Biology, 31|(19), 4327–4339.e6. https://doi.org/10.1016/j.cub.2021.07.062",
"Driscoll, L. N., Pettit, N. L., Minderer, M., Chettih, S. N., & Harvey, C. D. (2017). Dynamic reorganization of neuronal activity patterns in parietal cortex. |Cell, 170|(5), 986–999.e16. https://doi.org/10.1016/j.cell.2017.07.021",
"Ebrahimi, S., Lecoq, J., Rumyantsev, O., Tasci, T., Zhang, Y., Irimia, C., Li, J., Ganguli, S., & Schnitzer, M. J. (2022). Emergent reliability in sensory cortical coding and inter-area communication. |Nature, 605|(7911), 713–721. https://doi.org/10.1038/s41586-022-04724-y",
"Freeman, J., Brouwer, G. J., Heeger, D. J., & Merriam, E. P. (2011). Orientation decoding depends on maps, not columns. |Journal of Neuroscience, 31|(13), 4792–4804. https://doi.org/10.1523/JNEUROSCI.5160-10.2011",
"Henderson, M. M., Tarr, M. J., & Wehbe, L. (2023). A texture statistics encoding model reveals hierarchical feature selectivity across human visual cortex. |Journal of Neuroscience, 43|(22), 4144–4161. https://doi.org/10.1523/JNEUROSCI.1822-22.2023",
"Kriegeskorte, N., Mur, M., & Bandettini, P. (2008). Representational similarity analysis – connecting the branches of systems neuroscience. |Frontiers in Systems Neuroscience, 2|, 4. https://doi.org/10.3389/neuro.06.004.2008",
"Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. In D. Fleet, T. Pajdla, B. Schiele, & T. Tuytelaars (Eds.), |Computer Vision – ECCV 2014| (Vol. 8693, pp. 740–755). Springer. https://doi.org/10.1007/978-3-319-10602-1_48",
"Logothetis, N. K., Pauls, J., Augath, M., Trinath, T., & Oeltermann, A. (2001). Neurophysiological investigation of the basis of the fMRI signal. |Nature, 412|(6843), 150–157. https://doi.org/10.1038/35084005",
"Marks, T. D., & Goard, M. J. (2021). Stimulus-dependent representational drift in primary visual cortex. |Nature Communications, 12|, 5169. https://doi.org/10.1038/s41467-021-25436-3",
"Micou, C., & O'Leary, T. (2023). Representational drift as a window into neural and behavioural plasticity. |Current Opinion in Neurobiology, 81|, 102746. https://doi.org/10.1016/j.conb.2023.102746",
"Nir, Y., Fisch, L., Mukamel, R., Gelbard-Sagiv, H., Arieli, A., Fried, I., & Malach, R. (2007). Coupling between neuronal firing rate, gamma LFP, and BOLD fMRI is related to interneuronal correlations. |Current Biology, 17|(15), 1275–1285. https://doi.org/10.1016/j.cub.2007.06.066",
"Papale, P., Wang, F., Self, M. W., & Roelfsema, P. R. (2025). An extensive dataset of spiking activity to reveal the syntax of the ventral stream. |Neuron, 113|(4), 539–553.e5. https://doi.org/10.1016/j.neuron.2024.12.003",
"Portilla, J., & Simoncelli, E. P. (2000). A parametric texture model based on joint statistics of complex wavelet coefficients. |International Journal of Computer Vision, 40|(1), 49–70. https://doi.org/10.1023/A:1026553619983",
"Roth, Z. N., & Merriam, E. P. (2023). Representations in human primary visual cortex drift over time. |Nature Communications, 14|, 4422. https://doi.org/10.1038/s41467-023-40144-w",
"Rule, M. E., Loback, A. R., Raman, D. V., Driscoll, L. N., Harvey, C. D., & O'Leary, T. (2020). Stable task information from an unstable neural population. |eLife, 9|, e51121. https://doi.org/10.7554/eLife.51121",
"Rule, M. E., & O'Leary, T. (2022). Self-healing codes: How stable neural populations can track continually reconfiguring neural representations. |Proceedings of the National Academy of Sciences, 119|(7), e2106692119. https://doi.org/10.1073/pnas.2106692119",
"Sartzetaki, C., Roig, G., Snoek, C. G. M., & Groen, I. I. A. (2024). One hundred neural networks and brains watching videos: Lessons from alignment. |bioRxiv|. https://doi.org/10.1101/2024.12.05.626975",
"Simoncelli, E. P., & Freeman, W. T. (1995). The steerable pyramid: A flexible architecture for multi-scale derivative computation. In |Proceedings of the International Conference on Image Processing| (Vol. 3, pp. 444–447). IEEE. https://doi.org/10.1109/ICIP.1995.537667",
"Tootell, R. B. H., Hadjikhani, N. K., Vanduffel, W., Liu, A. K., Mendola, J. D., Sereno, M. I., & Dale, A. M. (1998). Functional analysis of primary visual cortex (V1) in humans. |Proceedings of the National Academy of Sciences, 95|(3), 811–817. https://doi.org/10.1073/pnas.95.3.811",
"Walther, A., Nili, H., Ejaz, N., Alink, A., Kriegeskorte, N., & Diedrichsen, J. (2016). Reliability of dissimilarity measures for multi-voxel pattern analysis. |NeuroImage, 137|, 188–200. https://doi.org/10.1016/j.neuroimage.2015.12.012",
"Xia, J., Marks, T. D., Goard, M. J., & Wessel, R. (2021). Stable representation of a naturalistic movie emerges from episodic activity with gain variability. |Nature Communications, 12|, 5170. https://doi.org/10.1038/s41467-021-25437-2",
"Ziv, Y., Burns, L. D., Cocker, E. D., Hamel, E. O., Ghosh, K. K., Kitch, L. J., El Gamal, A., & Schnitzer, M. J. (2013). Long-term dynamics of CA1 hippocampal place codes. |Nature Neuroscience, 16|(3), 264–266. https://doi.org/10.1038/nn.3329",
]

# pending in-doc suggestions applied in the build (text deletions)
DELETE_SNIPPETS = [" [TS was not run with matched voxel counts.]", " [TS: normalizations not run.]"]
