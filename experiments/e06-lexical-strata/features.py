"""Label-free lexical features. No verdicts or record identifiers enter this module."""
from collections import Counter
from functools import lru_cache
import re

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS, TfidfVectorizer
from nltk.stem import PorterStemmer

STEM = PorterStemmer()
STOP = set(ENGLISH_STOP_WORDS) | {'product','products','review','reviews','description','descriptions','details','features',
    'following','text','looking','requirements','mentions','mention','says','say','based','explicitly','clearly'}
STOP -= {'not','no','never','without'}

# Human query engineering, written from predicate definitions, not positive documents.
# These are broad subject cues, not executable paraphrases of the full condition.
ANCHORS = {
0:'paper card scrapbooking die cutting embossing stenciling cardstock craft',1:'kids children child age adult warning',
2:'dimensions dimension size length width height',5:'emoji emoticon',7:'intended users adults children kids age beginners professionals',
8:'refill refills replacement included',9:'package weight pound pounds lb lbs ounces oz',10:'best sellers rank ranking category',
11:'weight pounds lb lbs heavy',12:'newer version model upgraded updated',13:'dimensions thickness thick thin inch inches',
14:'colors colours assorted shades',15:'shimmer shimmering pearl pearlescent metallic glitter sparkle iridescent',
16:'method improve effect usage tips instructions use apply',17:'included components pieces items package count',
28:'glue adhesive wood wooden',29:'book books author paperback hardcover pages',36:'date first available published release',
37:'manufacturer brand',38:'problem limitation fix solve solution use case',39:'buy try order perfect amazing must great',
40:'intended users adults children kids age beginners professionals',41:'warranty guarantee duration coverage period',
44:'pieces items units count package quantity',45:'kids child children age years old school',46:'pieces items units count package quantity',
50:'fabric fray fraying unravel edges glue seam sew needle thread flexible stain',56:'primer filler filling gray grey layers 3d printing',
57:'spray paint plastic dinosaur fossil replica',58:'3d printer printing filament resin',
6:'shipping delivery arrived package shipment',18:'shipping delivery arrived week weeks days month',19:'shipping delivery arrived week weeks days month',
20:'arrived received delivered missing never package delivery',21:'replacement replaced refund service company quickly customer broken',
22:'wrong color colour delivered received',23:'wrong quantity count pieces missing received',24:'broken damaged cracked shattered arrived received',
25:'upgrade upgraded previous better improvement improved',26:'upgrade upgraded previous worse disappointing disappointed',
30:'quality good great but however unfortunately unsuitable situation needs',31:'price expensive overpriced value money worth cost',
32:'better alternative brand prefer recommend instead',33:'verified recommend recommendation not avoid',34:'good great bad terrible disappointed excellent love hate',
35:'personal own setup accessory use used attached fit',47:'christmas birthday holiday occasion wedding halloween easter party craft fair',
48:'initially first started stopped broke broken months weeks time later lasted',49:'pros cons positive negative good bad but however although'}


@lru_cache(maxsize=100000)
def stem(word):
    return STEM.stem(word)


def tokens(text):
    return [stem(w) for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", str(text).lower()) if w not in STOP]


def wordgrams(text):
    ts=tokens(text)
    return ts+['_'.join(pair)for pair in zip(ts,ts[1:])]


def bm25(counts, lengths, query_counts, k1=1.2, b=.75):
    n=counts.shape[0]
    df=np.asarray((counts>0).sum(axis=0)).ravel()
    avg=max(float(lengths.mean()),1.)
    norm=k1*(1-b+b*lengths/avg)
    result=np.zeros(n)
    for term,qtf in query_counts.items():
        freq=counts[:,term].toarray().ravel()
        idf=np.log1p((n-df[term]+.5)/(df[term]+.5))
        result += qtf*idf*freq*(k1+1)/(freq+norm+1e-12)
    return result


class View:
    def __init__(self,texts):
        self.texts=texts
        self.vectorizer=CountVectorizer(analyzer=tokens,max_features=60000)
        self.counts=self.vectorizer.fit_transform(texts).tocsr()
        self.lengths=np.asarray(self.counts.sum(axis=1)).ravel()
        self.word=TfidfVectorizer(analyzer=wordgrams,sublinear_tf=True,max_features=60000)
        self.word_matrix=self.word.fit_transform(texts)
        self.char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=50000,sublinear_tf=True)
        self.char_matrix=self.char.fit_transform(texts)

    def query_counts(self,text):
        return Counter(self.vectorizer.vocabulary_[w]for w in tokens(text)if w in self.vectorizer.vocabulary_)

    def build(self,query,anchor):
        features={}
        for k1 in [.6,1.2,2.]:
            for b in [0.,.5,1.]:
                features[f'bm25_k{k1}_b{b}']=bm25(self.counts,self.lengths,self.query_counts(query),k1,b)
        for k1 in [.6,1.2,2.]:
            features[f'anchor_bm25_k{k1}']=bm25(self.counts,self.lengths,self.query_counts(anchor),k1,.5)
        for name,text in [('raw',query),('anchor',anchor)]:
            features[f'tfidf_{name}']=(self.word_matrix@self.word.transform([text]).T).toarray().ravel()
            features[f'char_{name}']=(self.char_matrix@self.char.transform([text]).T).toarray().ravel()
            terms=list(self.query_counts(text))
            features[f'coverage_{name}']=np.asarray((self.counts[:,terms]>0).sum(axis=1)).ravel()/max(len(terms),1)
        patterns={
            'negation':r'\b(?:not|no|never|without|cannot|can\x27t|don\x27t|doesn\x27t|didn\x27t)\b',
            'contrast':r'\b(?:but|however|although|unfortunately|except|yet|though)\b',
            'positive':r'\b(?:good|great|excellent|perfect|love|best|recommend|amazing|useful)\b',
            'negative':r'\b(?:bad|poor|broken|wrong|disappoint\w*|expensive|problem\w*|difficult|worse|useless)\b',
            'numeric':r'\d+(?:\.\d+)?',
            'sentences':r'[.!?]+',
        }
        for name,pattern in patterns.items():
            features[name+'_logcount']=np.log1p([len(re.findall(pattern,t.lower()))for t in self.texts])
        features['length_log']=np.log1p([len(t.split())for t in self.texts])
        features['chars_log']=np.log1p([len(t)for t in self.texts])
        features['positive_negative']=features['positive_logcount']*features['negative_logcount']
        features['contrast_polarity']=features['positive_negative']*features['contrast_logcount']
        return features
