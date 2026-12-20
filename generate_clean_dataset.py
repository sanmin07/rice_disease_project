# -*- coding: utf-8 -*-
"""
Clean Dataset Generator
Format: problem_type, symptoms, cause, treatment, pesticides
"""

import pandas as pd

# ==========================================
# ရောဂါ/ပိုး ၂၁ မျိုး - သန့်ရှင်းတဲ့ Format
# ==========================================

data = [
    # ========== ဖျက်ပိုး ၁၁ မျိုး ==========
    {
        "problem_type": "အဝါရောင်ဆစ်ပိုး",
        "symptoms": "ပင်ပွားစည်းချိန်တွင် အူပုတ် (Dead heart) ဖြစ်သည်။ ခေါင်ညွှန့်များ ဝါခြောက်လာသည်။ အနှံထွက်ချိန်တွင် အနှံဖြူ (White head) တွေ့ရသည်။",
        "cause": "အဝါရောင်ဆစ်ပိုး (Yellow Stem Borer) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "မီးထောင်ချောက်ထွန်းပါ။ ရိတ်သိမ်းပြီး ရိုးပြတ်များမီးရှို့ပါ။ ကန်သင်းပေါ်တွင် ပန်းပင်များစိုက်ပါ။",
        "pesticides": "Cartap hydrochloride, Acephate"
    },
    {
        "problem_type": "ရွက်လိပ်ရွက်ခေါက်ပိုး",
        "symptoms": "စပါးများကွက်၍ဖြူနေသည်။ ပြွန်ပုံရွက်လိပ်များအတွင်း လောက်ကောင်ငယ်များတွေ့ရသည်။",
        "cause": "ရွက်လိပ်ရွက်ခေါက်ပိုး (Rice Leaf Folder) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ပေါင်းမြက်ရှင်းလင်းပါ။ မိတ်ဆွေပိုးများထိန်းသိမ်းပါ။",
        "pesticides": "Chlorpyrifos, Cartap hydrochloride, Lambda-Cyhalothrin, Acephate"
    },
    {
        "problem_type": "စပါးနှံစုပ်ပိုး",
        "symptoms": "စပါးစေ့အချို့ ဖျင်းခြင်း၊ အညိုရောင်စွန်းထင်းခြင်းတွေ့ရသည်။ နံနက်စောစောနှင့် ညနေပိုင်းတွင် စပါးစေ့နို့ရည်များကို စုပ်စားသည်။",
        "cause": "စပါးနှံစုပ်ပိုး (Rice Bug) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ညနေနေအေးချိန်တွင် ဆေးဖျန်းပါ။ ပေါင်းမြက်များရှင်းလင်းပါ။",
        "pesticides": "Cartap hydrochloride, Dimethoate"
    },
    {
        "problem_type": "စပါးဖြုတ်ပိုး",
        "symptoms": "အရွက်များဝါခြောက်သွားသည်။ မီးလောင်ထားသကဲ့သို့ ဖြုတ်လောင်ရောဂါ (Hopper burn) တွေ့ရသည်။",
        "cause": "စပါးဖြုတ်ပိုး (Rice Planthopper) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "အပင်ခြေရောက်အောင် ဆေးပက်ဖျန်းပါ။ ရေထုတ်ပါ။ ပိုတက်မြေသြဇာထည့်ပါ။",
        "pesticides": "Dimethoate, Cartap hydrochloride, Acephate, Acetamiprid"
    },
    {
        "problem_type": "စပါးကြက်သွန်မြိတ်ပိုး",
        "symptoms": "စိမ်းဝါဖျော့ရောင် ပြွန်ပုံပုလုံးရည်များတွေ့ရသည်။ ပင်ပွားသစ်များ၏အခြေ ရောင်ရမ်းကာ ဖုလုံးဖြစ်လာသည်။",
        "cause": "စပါးကြက်သွန်မြိတ်ပိုး (Rice Gall Midge) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "တစ်ကွင်းတစ်စပ်တည်း အပြီးစိုက်ပါ။ ပေါင်းမြက်ရှင်းလင်းပါ။",
        "pesticides": "Acephate, Cartap hydrochloride, Dimethoate"
    },
    {
        "problem_type": "ငမြောင်တောင်",
        "symptoms": "အရွက်များ ပြတ်ခြင်း၊ ပဲ့ခြင်း၊ ပေါက်ခြင်းတွေ့ရသည်။ အကွက်လိုက် ကျွဲနွားစားသကဲ့သို့ တွေ့ရသည်။",
        "cause": "ငမြောင်တောင် (Rice Armyworm) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "Trichogramma ဥကပ်ပါးနဂျီလွှတ်ပါ။ ဘဲများစေလွှတ်၍စားစေပါ။",
        "pesticides": "Chlorpyrifos"
    },
    {
        "problem_type": "စပါးပိုးလောင်မီး",
        "symptoms": "အရွက်တွင် လှိုဏ်ခေါင်းများတွေ့ရသည်။ စပါးခင်းတစ်ခုလုံး မီးလောင်ထားသကဲ့သို့ ဝါပြီးခြောက်သွားသည်။",
        "cause": "စပါးပိုးလောင်မီး (Rice Whorl Maggot) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ရေထုတ်ပါ။ အရွက်ထိပ်ဖျားများဖြတ်ပေးပါ။",
        "pesticides": "Acephate, Cartap hydrochloride"
    },
    {
        "problem_type": "သရစ်ပိုး",
        "symptoms": "အရွက်ထိပ်ဖျားများဝါခြောက်၍ ရွက်လိပ်ဝင်သွားသည်။ အရွက်ပေါ်တွင် အဖြူရောင်အပြောက်များတွေ့ရသည်။",
        "cause": "သရစ်ပိုး (Rice Thrips) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "၁၂နာရီကြာရေမြုပ်ပေးပါ။ ပန်းပွင့်ချိန်တွင် Dimethoate မဖျန်းရ။",
        "pesticides": "Acephate, Dimethoate"
    },
    {
        "problem_type": "ရွက်လိမ်အိမ်ပိုး",
        "symptoms": "စပါးရွက်များကို အလျားလိုက်အလိပ်ပြုလုပ်ထားသည်။ အလိပ်အတွင်းနေ၍ အရွက်အောက်မျက်နှာပြင်ကို ခြစ်စားသည်။",
        "cause": "ရွက်လိမ်အိမ်ပိုး (Rice Caseworm) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ရေ ၂-၃ရက်ထုတ်ပစ်ပါ။",
        "pesticides": "Cartap hydrochloride, Chlorpyrifos, Lambda-Cyhalothrin"
    },
    {
        "problem_type": "နှံဖြတ်ပိုး",
        "symptoms": "စပါးရွက်ကြောသာကျန်ပြီး အရွက်များစုတ်ပြတ်နေသည်။ ညနေနေဝင်ချိန်မှ မိုးသောက်ချိန်ထိ အနှံများကို ကိုက်ဖြတ်စားသည်။",
        "cause": "နှံဖြတ်ပိုး (Rice Ear-cutting Caterpillar) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ရေသွင်းပါ။ ရိုးပြတ်များမီးရှို့ပါ။",
        "pesticides": "Chlorpyrifos, Lambda-Cyhalothrin"
    },
    {
        "problem_type": "ဂျပိုးနက်",
        "symptoms": "အပင်ရည်ကိုစုပ်စားသဖြင့် အပင်ခြောက်သွေ့လာသည်။ တစ်ကွင်းလုံးဝါနေသည့် ဂျပိုးလောင်လက္ခဏာ (Bugburn) တွေ့ရသည်။",
        "cause": "ဂျပိုးနက် (Black Bug) ဖျက်ပိုးကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ရေအမြင့်မြှင့်၍ ၂-၃ရက်သွင်းထားပါ။",
        "pesticides": "Acephate, Imidacloprid, Dimethoate"
    },

    # ========== ရောဂါ ၁၀ မျိုး ==========
    {
        "problem_type": "စပါးဂုတ်ကျိုးရောဂါ",
        "symptoms": "အရွက်ပေါ်တွင် လွန်းပုံသဏ္ဍာန် ရောဂါကွက်များတွေ့ရသည်။ စပါးနှံအဆစ်(ဂုတ်)တွင် အညိုရောင်အကွက်ဖြစ်ပြီး ကျိုးကျတတ်သည်။",
        "cause": "မှိုရောဂါ (Fusarium moniliforme) ကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ရောဂါရပင်ကြွင်းများမီးရှို့ပါ။ ပိုတက်ရှ်မြေသြဇာထည့်ပါ။",
        "pesticides": "Isoprothiolane, Tricyclazole, Thiophanate methyl"
    },
    {
        "problem_type": "စပါးရွက်ဖုံးပုပ်ရောဂါ",
        "symptoms": "အလံရွက်၏ ရွက်ဖုံးပေါ်တွင် မီးခိုးရောင်အနာကွက်တွေ့ရသည်။ ရွက်ဖုံးအတွင်းဘက်တွင် ဖြူဖွေးသောမှိုတွေ့ရသည်။",
        "cause": "မှိုရောဂါ (Sarocladium oryzae) ကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ရောဂါကင်းမျိုးစေ့သုံးပါ။",
        "pesticides": "Propiconazole, Chlorothalonil, Thiophanate methyl, Benomyl"
    },
    {
        "problem_type": "စပါးရွက်ဖုံးခြောက်ရောဂါ",
        "symptoms": "ရွက်ဖုံးပေါ်တွင် စိမ်းညိုရောင် လုံးရှည်ပုံအကွက်ဖြစ်ပေါ်သည်။ ပင်ခြေနှင့်မြေကြီးထဲတွင် မှိုအလုံးငယ်များတွေ့ရသည်။",
        "cause": "မှိုရောဂါ (Sclerotium oryzae) ကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ပင်ကြွင်းများမီးရှို့ပါ။ သီးလှည့်စိုက်ပါ။",
        "pesticides": "Azoxystrobin, Hexaconazole, Propiconazole, Validamycin, Trichoderma"
    },
    {
        "problem_type": "စပါးရွက်ညိုပြောက်ရောဂါ",
        "symptoms": "အရွက်ပေါ်တွင် ဘဲဥပုံအညိုရောင်ပြောက်များတွေ့ရသည်။ အညိုရောင်အနားရစ်၊ မီးခိုးရောင်ဗဟိုအကွက်များတွေ့ရသည်။",
        "cause": "မှိုရောဂါ (Bipolaris oryzae) ကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ခံနိုင်ရည်ရှိသောမျိုးစိုက်ပါ။ မြေသြဇာမျှတစွာသုံးပါ။",
        "pesticides": "Propiconazole, Thiophanate methyl, Chlorothalonil, Carbendazim"
    },
    {
        "problem_type": "စပါးမှိုသီးရောဂါ",
        "symptoms": "စပါးစေ့များ ပုံမှန်ထက် ၂ဆခန့်ကြီးမားသည်။ စပါးနှံတွင် အစိမ်းရောင်မှိုအစုအခဲများဖုံးအုပ်နေသည်။",
        "cause": "မှိုရောဂါ (Ustilaginoidea virens) ကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ဖုံးတုံးလုံးတုံးချိန်မတိုင်မီ ကြိုတင်ဆေးပက်ဖျန်းပါ။",
        "pesticides": "Propiconazole, Azoxystrobin, Benomyl, Carbendazim"
    },
    {
        "problem_type": "ဘက်တီးရီးယားရွက်စင်းရောဂါ",
        "symptoms": "ရွက်ကြောနှင့်အပြိုင် ရေစိုနာအစင်းများတွေ့ရသည်။ ရောဂါပြင်းထန်ပါက တစ်ခင်းလုံး လိမ္မော်ရောင်သန်းနေသည်။",
        "cause": "ဘက်တီးရီးယား (Xanthomonas oryzae pv. oryzicola) ကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ခံနိုင်ရည်ရှိသောမျိုးစိုက်ပါ။ ပုလဲဓာတ်လွန်ကဲစွာမသုံးပါနှင့်။",
        "pesticides": "Kasugamycin, Bismerthiazol, Copper oxychloride, Copper hydroxide"
    },
    {
        "problem_type": "စပါးပင်နီမတုတ်ရောဂါ",
        "symptoms": "ရွက်နုများ၏အခြေတွင် အဖြူစက်များတွေ့ရသည်။ အသစ်ထွက်လာသောရွက်သစ်များ တွန့်လိမ်နေသည်။",
        "cause": "နီမတုတ် (Aphelenchoides besseyi) ကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ရိုးပြတ်များမီးရှို့ပါ။ မျိုးစေ့ကို ဆားရေဖြင့်ရွေးချယ်ပါ။",
        "pesticides": "Diazinon, Carbofuran"
    },
    {
        "problem_type": "စပါးရွက်ဖျားဖြူနီမတုတ်ရောဂါ",
        "symptoms": "အပင်ငယ်စဉ်တွင် ရွက်ဖျားများ ဖြူနေသည်။ စပါးစေ့များတွန့်လိမ်ပြီး အဆံအရောင်ပြောင်းသည်။",
        "cause": "နီမတုတ် (Aphelenchoides besseyi) ကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "မျိုးစေ့ကို ဆားရေဖြင့် ၂၄နာရီစိမ်ပြီး စိုက်ပျိုးပါ။",
        "pesticides": "မရှိ (မျိုးစေ့ကုသခြင်းဖြင့်သာ)"
    },
    {
        "problem_type": "စပါးမြစ်ဖုနီမတုတ်ရောဂါ",
        "symptoms": "အရွက်များဝါခြင်း၊ အပင်များပုနေခြင်း။ အမြစ်များ ဖေါင်းနေခြင်း၊ ဖုနေခြင်း။",
        "cause": "နီမတုတ် (Meloidogyne graminicola) ကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ရေအမြဲသွင်းထားပါ။ သီးလှည့်စိုက်ပါ။",
        "pesticides": "Diazinon, Carbofuran"
    },
    {
        "problem_type": "စပါးမြစ်ပုပ်နီမတုတ်ရောဂါ",
        "symptoms": "အကွက်လိုက်အပင်များပုနေသည်။ အရွက်များဝါနေပြီး အမြစ်များ သံချေးရောင်ပြောင်းနေသည်။",
        "cause": "နီမတုတ် (Meloidogyne spp.) ကြောင့်ဖြစ်ပွားသည်။",
        "treatment": "ခံနိုင်ရည်ရှိသောမျိုးစိုက်ပါ။ သီးလှည့်စိုက်ပါ။ သဘာဝမြေသြဇာထည့်ပါ။",
        "pesticides": "Diazinon, Carbofuran"
    }
]

# DataFrame ဖန်တီး
df = pd.DataFrame(data)

# CSV သိမ်း
output_file = 'rice_disease_clean_data.csv'
df.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"✅ CSV ဖိုင် ဖန်တီးပြီးပါပြီ!")
print(f"📁 ဖိုင်: {output_file}")
print(f"📊 စုစုပေါင်း: {len(df)} မျိုး")
print(f"\n📋 Column များ:")
for col in df.columns:
    print(f"  - {col}")
print(f"\n📊 ဒေတာ နမူနာ:")
print(df[['problem_type', 'pesticides']].head(10).to_string())