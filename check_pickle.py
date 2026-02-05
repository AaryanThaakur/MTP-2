import pickle, os, sys
p = r"C:\Users\ARYAN THAKUR\Desktop\VTCNN+\Automatic-Modulation-Classification\RML2016.10a_dict.pkl\RML2016.10a_dict.pkl"
print('path:', p)
print('exists:', os.path.exists(p))
if not os.path.exists(p):
    sys.exit(1)
try:
    with open(p, 'rb') as f:
        d = pickle.load(f, encoding='bytes')
except Exception as e:
    print('error loading pickle:', type(e), e)
    sys.exit(1)
print('entries:', len(d))
keys = list(d.keys())
for k in keys[:10]:
    mod = k[0].decode() if isinstance(k[0], bytes) else k[0]
    snr = k[1]
    print(mod, snr, '->', d[k].shape)
print('sample dtype:', d[keys[0]].dtype)