"""Train a compact Digits MLP and export a hardware-defined integer model.

The test partition is used only for final evaluation. Calibration uses training
activations, and the floating checkpoint is chosen by validation loss.
"""
from pathlib import Path
import argparse,copy,hashlib,json,math,platform
import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT=Path(__file__).resolve().parents[1]
SEED=3700

def pow2_scale(values):
    maximum=float(np.max(np.abs(values)))
    exponent=math.ceil(math.log2(max(maximum,1e-12)/127))
    return exponent,2.0**exponent

def quantize_model(state,calibration):
    w1=state['0.weight'].numpy();b1=state['0.bias'].numpy()
    w2=state['2.weight'].numpy();b2=state['2.bias'].numpy()
    e1,s1=pow2_scale(w1);e2,s2=pow2_scale(w2)
    hidden=np.maximum(calibration@w1.T+b1,0)
    eh,sh=pow2_scale(hidden)
    input_scale=1/16
    shift=eh-(-4+e1)
    assert 1<=shift<=11,('Unexpected requantization shift',shift)
    model=dict(shape=[64,6,10],input_scale=input_scale,weight1_scale=s1,hidden_scale=sh,weight2_scale=s2,
        hidden_shift=shift,rounding='ReLU then add 2**(shift-1), arithmetic right shift, saturate to 127',
        w1=np.clip(np.rint(w1/s1),-127,127).astype(np.int8).tolist(),
        w2=np.clip(np.rint(w2/s2),-127,127).astype(np.int8).tolist(),
        b1=np.rint(b1/(input_scale*s1)).astype(np.int32).tolist(),
        b2=np.rint(b2/(sh*s2)).astype(np.int32).tolist())
    return model

def integer_forward(raw,model):
    raw=np.asarray(raw,dtype=np.int64)
    acc=raw@np.asarray(model['w1'],dtype=np.int64).T+np.asarray(model['b1'],dtype=np.int64)
    h=np.minimum((np.maximum(acc,0)+(1<<(model['hidden_shift']-1)))>>model['hidden_shift'],127)
    logits=h@np.asarray(model['w2'],dtype=np.int64).T+np.asarray(model['b2'],dtype=np.int64)
    assert np.max(np.abs(acc))<2**31 and np.max(np.abs(logits))<2**31
    return acc,h,logits

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--out', type=Path, default=ROOT / 'build/retrained')
    args = parser.parse_args()
    if args.epochs < 10:
        parser.error('--epochs must be at least 10 for validation-based checkpoint selection')
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED);np.random.seed(SEED);torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset=load_digits();raw=dataset.data.astype(np.int64);labels=dataset.target
    indices=np.arange(len(labels))
    trainval,test=train_test_split(indices,test_size=.2,random_state=SEED,stratify=labels)
    train,val=train_test_split(trainval,test_size=.2,random_state=SEED+1,stratify=labels[trainval])
    inputs=torch.tensor(raw/16,dtype=torch.float32);targets=torch.tensor(labels,dtype=torch.long)
    net=torch.nn.Sequential(torch.nn.Linear(64,6),torch.nn.ReLU(),torch.nn.Linear(6,10))
    optimizer=torch.optim.Adam(net.parameters(),lr=.015,weight_decay=1e-4)
    loss_fn=torch.nn.CrossEntropyLoss();best_loss=float('inf');best=None;best_epoch=0;history=[]
    for epoch in range(1,args.epochs+1):
        net.train();optimizer.zero_grad();loss=loss_fn(net(inputs[train]),targets[train]);loss.backward();optimizer.step()
        if epoch%10==0:
            net.eval()
            with torch.no_grad():
                vloss=float(loss_fn(net(inputs[val]),targets[val]));vacc=float((net(inputs[val]).argmax(1)==targets[val]).float().mean())
            history.append(dict(epoch=epoch,training_loss=float(loss.detach()),validation_loss=vloss,validation_accuracy=vacc))
            if vloss<best_loss:best_loss=vloss;best=copy.deepcopy(net.state_dict());best_epoch=epoch
            if epoch-best_epoch>=200:break
    assert best is not None
    net.load_state_dict(best);net.eval()
    model=quantize_model(best,raw[train]/16)
    acc,h,logits=integer_forward(raw[test],model)
    qpred=np.argmax(logits,axis=1)
    with torch.no_grad():fpred=net(inputs[test]).argmax(1).numpy()
    # One pre-ordered test sample per true class, then two fixed remaining test
    # samples. Selection is independent of whether a prediction is correct.
    selected=[]
    for label in range(10):selected.append(int(next(i for i in test if labels[i]==label)))
    selected.extend([int(i) for i in test if i not in selected][:2])
    samples=[]
    for index in selected:
        a,hidden,z=integer_forward(raw[index:index+1],model)
        samples.append(dict(dataset_index=index,label=int(labels[index]),input=raw[index].tolist(),
            hidden_acc=a[0].tolist(),hidden=hidden[0].tolist(),logits=z[0].tolist(),prediction=int(np.argmax(z[0]))))
    summary=dict(seed=SEED,shape=[64,6,10],dataset='sklearn.datasets.load_digits (8x8, 10 classes)',
        dataset_source='https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html',
        dataset_sha256=hashlib.sha256(raw.tobytes()+labels.astype(np.int64).tobytes()).hexdigest(),
        split=dict(train=len(train),validation=len(val),test=len(test),train_indices=train.tolist(),validation_indices=val.tolist(),test_indices=test.tolist()),
        checkpoint_epoch=best_epoch,epochs_executed=epoch,validation_loss=best_loss,
        fp32_test_correct=int(np.sum(fpred==labels[test])),int8_test_correct=int(np.sum(qpred==labels[test])),
        fp32_test_accuracy=float(np.mean(fpred==labels[test])),int8_test_accuracy=float(np.mean(qpred==labels[test])),
        fp32_int8_prediction_agreement=float(np.mean(qpred==fpred)),
        hidden_test_saturation_fraction=float(np.mean(h==127)),
        fp32_parameter_bytes=460*4,int8_weight_and_int32_bias_bytes=444+16*4,
        scale_metadata='Three scale constants plus fixed input scale; not included in tensor payload size',
        rtl_sample_count=len(samples),rtl_selection='First held-out sample of each true class, followed by first two unused held-out samples; no filtering by correctness',
        environment=dict(python=platform.python_version(),torch=torch.__version__,numpy=np.__version__))
    (output/'model_int8.json').write_text(json.dumps(model,indent=2),encoding='utf-8')
    (output/'samples.json').write_text(json.dumps(samples,indent=2),encoding='utf-8')
    (output/'training_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    (output/'training_history.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
    torch.save(best,output/'model_fp32.pt')
    np.savez_compressed(output/'heldout_predictions.npz',indices=test,labels=labels[test],fp32=fpred,int8=qpred,integer_logits=logits)
    print(f'Train/validation/test: {len(train)}/{len(val)}/{len(test)}; best epoch {best_epoch}')
    print(f'FP32 test {summary["fp32_test_correct"]}/{len(test)} ({summary["fp32_test_accuracy"]:.2%})')
    print(f'INT8 test {summary["int8_test_correct"]}/{len(test)} ({summary["int8_test_accuracy"]:.2%})')
    print(f'Integer tensor payload: 508 B; hidden shift={model["hidden_shift"]}; {len(samples)} RTL samples exported')

if __name__=='__main__':main()
