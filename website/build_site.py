"""Inlines lineup_data.json into the template -> Las_Vegas_Lineup_Lab.html (standalone) + lineup_lab.artifact.html (preview).
Run from the website folder after `python analysis/export_web_data.py`."""
t = open("lineup_lab.template.html", encoding="utf-8").read(); d = open("lineup_data.json", encoding="utf-8").read()
art = t.replace("__DATA__", d); open("lineup_lab.artifact.html", "w", encoding="utf-8").write(art)
he = art.index("</style>") + 8
full = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n'
        + art[:he] + "\n</head>\n<body>\n" + art[he:] + "\n</body>\n</html>\n")
open("Las_Vegas_Lineup_Lab.html", "w", encoding="utf-8").write(full); print("built", len(full) // 1024, "KB")
