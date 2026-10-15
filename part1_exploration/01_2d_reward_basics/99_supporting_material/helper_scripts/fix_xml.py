"""
Fix easy.xml — removes XML comments that are incorrectly placed
inside opening tags (which is invalid XML syntax).
Run this once: python fix_xml.py
"""
import re

with open('easy.xml', 'r', encoding='utf-8') as f:
    content = f.read()

original = content

def remove_inline_comments(text):
    result = []
    i = 0
    in_tag = False
    while i < len(text):
        if text[i:i+4] == '<!--' and in_tag:
            end = text.find('-->', i)
            if end != -1:
                i = end + 3
            else:
                i += 4
            continue
        if text[i] == '<' and text[i:i+4] != '<!--':
            in_tag = True
        elif text[i] == '>':
            in_tag = False
        result.append(text[i])
        i += 1
    return ''.join(result)

content = remove_inline_comments(content)

with open('easy.xml', 'w', encoding='utf-8') as f:
    f.write(content)

# Verify with Python's XML parser
import xml.etree.ElementTree as ET
try:
    ET.parse('easy.xml')
    print('easy.xml fixed successfully — XML parses OK')
    print('Now run: python ppo_sparse.py --train')
except ET.ParseError as e:
    print(f'Still broken: {e}')