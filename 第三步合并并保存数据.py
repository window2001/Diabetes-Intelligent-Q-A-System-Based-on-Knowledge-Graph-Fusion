import pandas as pd
import numpy as np
import json

with open('triplets_diabetes_classified_sro0-3542.json',encoding='utf-8') as file:
    data1 = json.load(file)

with open('triplets_diabetes_classified_sro3542-11190.json', encoding='utf-8') as file:
    data2 = json.load(file)


with open('triplets_diabetes_classified_sro11191-.json', encoding='utf-8')  as file:
    data3 = json.load(file)


data = data1 + data2 + data3

with open('all_data.json', 'w', encoding='utf-8') as  outfile:
    json.dump(data, outfile, ensure_ascii=False, indent=4)