import numpy as np
from speechlab.features import frame_signal,segment_speech,stable_segment,fft_frames,mfcc_frames,delta
from speechlab.templates import average_templates,kmeans_templates,predict_euclidean
from speechlab.hmm import GMMHMM


def test_frames():
    assert frame_signal(np.zeros(16000)).shape == (98,400)
    assert frame_signal(np.zeros(30)).shape == (1,400)


def test_segment():
    x=np.r_[np.zeros(3200),.6*np.sin(2*np.pi*180*np.arange(8000)/16000),np.zeros(3200)]
    a,b=segment_speech(x)
    assert 2500<a<4200 and 10300<b<12000
    assert 2000<len(stable_segment(x,(a,b)))<4500


def test_features():
    t=np.arange(16000)/16000
    x=np.sin(2*np.pi*220*t)+.5*np.sin(2*np.pi*440*t)
    assert fft_frames(x,512).shape[1]==512
    assert mfcc_frames(x,13).shape[1]==13
    assert mfcc_frames(x,26).shape[1]==26
    assert mfcc_frames(x,39).shape[1]==39
    assert delta(np.ones((12,13))).shape==(12,13)


def test_templates():
    data=[(np.ones((10,13))*i+np.arange(10)[:,None]*.01,y) for i,y in enumerate('aeiou')]
    templates=average_templates(data)
    label,_=predict_euclidean(np.ones((3,13))*2,templates)
    assert label=='i'
    assert len(kmeans_templates(data,2))==5


def test_hmm_synthetic():
    rng=np.random.default_rng(42)
    a=[rng.normal(-2,.2,(20,3)) for _ in range(4)]
    b=[rng.normal(2,.2,(20,3)) for _ in range(4)]
    m1=GMMHMM(3,1,n_iter=4).fit(a)
    m2=GMMHMM(3,1,n_iter=4).fit(b)
    assert m1.score(a[0])>m2.score(a[0])
    assert np.isfinite(m1.history).all()


def test_group_split_no_speaker_leakage(tmp_path):
    from speechlab.data import Record
    from speechlab.experiments import fold_indices
    records=[Record(tmp_path/f'{speaker}/{v}.wav',speaker,v) for speaker in range(8) for v in 'aeiou']
    for tr,va in fold_indices(records,folds=4):
        a={records[i].speaker for i in tr}
        b={records[i].speaker for i in va}
        assert not a.intersection(b)
        assert len(va)>0
