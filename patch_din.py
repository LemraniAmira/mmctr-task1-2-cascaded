import os, shutil, sys

p = r"src\DIN.py"
bak = r"src\DIN_original.py.bak"
if not os.path.exists(bak):
    shutil.copy(p, bak)

s = open(p, encoding="utf-8").read()

a1 = "input_dim = feature_map.sum_emb_out_dim() + self.item_info_dim"
b1 = "input_dim = feature_map.sum_emb_out_dim() + 2 * self.item_info_dim"

a2 = "emb_list += [target_emb, pooling_emb]"
b2 = ("m = mask.unsqueeze(-1)\n"
      "        mean_emb = (sequence_emb * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)\n"
      "        emb_list += [target_emb, pooling_emb, mean_emb]")

for a in (a1, a2):
    if s.count(a) != 1:
        sys.exit("pattern introuvable ou repete: " + a)

s = s.replace(a1, b1).replace(a2, b2)
open(p, "w", encoding="utf-8").write(s)
print("DIN.py modifie")