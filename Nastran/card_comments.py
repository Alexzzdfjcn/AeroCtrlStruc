from __future__ import annotations


CardCommentSpec = list[list[str]]


CARD_COMMENT_FIELDS: dict[str, CardCommentSpec] = {
    "MAT1": [["MID", "E", "G", "NU", "RHO", "A", "TREF", "GE"]],
    "PSHELL": [
        ["PID", "MID1", "T", "MID2", "12I/T3", "MID3", "TS/T", "NSM"],
        ["Z1", "Z2", "MID4"],
    ],
    "GRID": [["NID", "CP", "X1", "X2", "X3", "CD", "PS", "SEID"]],
    "CTRIA3": [["EID", "PID", "G1", "G2", "G3"]],
    "CQUAD4": [["EID", "PID", "G1", "G2", "G3", "G4"]],
    "PBAR": [["PID", "MID", "A", "I1", "I2", "J", "NSM"]],
    "PBEAM": [
        ["PID", "MID", "X/XB", "SO", "A", "I1", "I2", "I12"],
        ["J", "NSM", "C1", "C2", "D1", "D2", "E1", "E2"],
    ],
    "CBAR": [["EID", "PID", "GA", "GB", "X1", "X2", "X3", "OFFT", "PA", "PB"]],
    "CBEAM": [["EID", "PID", "GA", "GB", "X1", "X2", "X3", "OFFT", "BIT", "PA", "PB"]],
    "CONM2": [
        ["EID", "G", "CID", "M", "X1", "X2", "X3"],
        ["I11", "I21", "I22", "I31", "I32", "I33"],
    ],
    "PARAM": [["N", "V1", "V2", "V3", "V4", "V5", "V6", "V7"]],
    "SPC": [["SID", "G1", "C1", "D1", "G2", "C2", "D2"]],
    "SPC1": [["SID", "C", "G1", "G2", "G3", "THRU", "GID"]],
    "SUPORT": [["ID1", "C1", "ID2", "C2", "ID3", "C3"]],
    "SUPORT1": [["SID", "ID1", "C1", "ID2", "C2", "ID3", "C3"]],
    "EIGRL": [["SID", "V1", "V2", "ND", "MSGLVL", "MAXSET", "SHFSCL", "NORM"]],
    "AEROS": [["ACSID", "RCSID", "CREF", "BREF", "SREF"]],
    "AEGRID": [["ID", "CP", "X", "Y", "Z"]],
    "AETRIA3": [["EID", "CMPID", "G1", "G2", "G3"]],
    "AEQUAD4": [["EID", "CMPID", "G1", "G2", "G3", "G4"]],
    "AEPARM": [["ID", "LABEL", "UNITS"]],
    "AESTAT": [["ID", "LABEL"]],
    "AELINK": [["ID", "LABLD", "LABL1", "C1", "LABL2", "C2", "LABL3", "C3"]],
    "AESURF": [
        ["ID", "LABEL", "CID1", "ALID1", "CID2", "ALID2", "EFF", "LDW"],
        ["CREFC", "CREFS", "PLLIM", "PULIM", "HMLLIM", "HMULIM", "TQLLIM", "TQULIM"],
    ],
    "UXVEC": [
        ["ID"],
        ["LABEL1", "UX1", "LABEL2", "UX2", "LABEL3", "UX3", "LABEL4", "UX4"],
    ],
    "AEPRESS": [["MACH", "SYMXZ", "SYMXY", "UXID", "DMIJ", "DMIJI"]],
    "AEFORCE": [["MACH", "SYMXZ", "SYMXY", "UXID", "MESH", "LSET", "DMIK", "PERQ"]],
    "TRIM": [
        ["ID", "MACH", "Q", "LABEL1", "UX1", "LABEL2", "UX2", "AEQR"],
        ["LABEL3", "UX3", "LABEL4", "UX4", "LABEL5", "UX5"],
    ],
    "DMIJ": [
        ["NAME", "0", "IFO", "TIN", "TOUT", "POLAR", "", "NCOL"],
        ["NAME", "GJ", "CJ", "", "GI", "CI", "Ai", "Bi"],
    ],
    "DMIK": [
        ["NAME", "0", "IFO", "TIN", "TOUT", "POLAR", "", "NCOL"],
        ["NAME", "GJ", "CJ", "", "GI", "CI", "Ai", "Bi"],
    ],
    "AELIST": [["SID", "ID1", "ID2", "ID3", "THRU", "IDN"]],
    "SET1": [["SID", "ID1", "ID2", "ID3", "THRU", "IDN"]],
    "SPLINE6": [
        ["EID", "CAERO", "AELIST", "", "SETG", "DZ", "METHOD", "USAGE"],
        ["VSTYPE", "VSLIST", "I2VNUM", "D2VNUM", "METHVS", "DZR", "METHCON", "NGRID"],
        ["ELTOL", "NCYCLE", "AUGWEI"],
    ],
    "RBE2": [["EID", "GN", "CM", "GM1", "GM2", "GM3", "GM4", "GM5"]],
    "RBE3": [["EID", "","REFG", "REFC", "WT1", "C1", "G1", "G2"]],
}


def _field_width(size: int) -> int:
    return 16 if size == 16 else 8


def _comment_field(label: str, width: int) -> str:
    clipped_label = label[:width]
    if not clipped_label.strip():
        return " " * width
    return clipped_label.rjust(width)


def format_card_comment_lines(card_name: str, size: int = 8) -> list[str]:
    """Return fixed-field aligned comment rows for one BDF card type."""

    field_rows = CARD_COMMENT_FIELDS.get(card_name)
    if not field_rows:
        return []

    width = _field_width(size)
    first_field = "$" + (" " * 7)
    lines = ["$\n"]
    for row in field_rows:
        lines.append((first_field + "".join(_comment_field(label, width) for label in row)).rstrip() + "\n")
    return lines


def select_card_comments(*card_names: str) -> dict[str, CardCommentSpec]:
    return {
        card_name: CARD_COMMENT_FIELDS[card_name]
        for card_name in card_names
        if card_name in CARD_COMMENT_FIELDS
    }
