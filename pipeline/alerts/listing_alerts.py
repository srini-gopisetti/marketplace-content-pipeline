"""Daily listing alerts: what changed on our Amazon listings since the last load.

Compares the two most recent daily snapshots Northwind already lands in
Snowflake (SP-API data, no Keepa):

    MKTPLACE_DEV.LANDING.AMAZON_LISTING_ITEMS       status, price, issues
    MKTPLACE_DEV.LANDING.AMAZON_SUPPRESSED_LISTINGS suppressed listings

and reports, per seller SKU:

    Stopped being buyable   BUYABLE yesterday, not today
    Lost its price          had an offer price yesterday, none today
    New error               an error-level issue code it didn't have before
    New listing with error  a listing that first appeared in the last two
                            loads and already has an error
    Newly suppressed        in today's suppressed report, not yesterday's
    Gone from the report    listed yesterday, missing today
    Buyable again           the good news, so a fix can be confirmed

Amazon's daily status flaps (see WINDOW below), so a change only counts
when a listing was steady for the earlier loads and then changed on the
last two: alerts are about two days behind Amazon, but they're real.

"Gone from the report" is only itemised when today's load is about as
big as yesterday's: a load that came in short would otherwise read as
thousands of deleted listings. The alert says when that happens.

This is the stand-in for Amazon's push notifications (SP-API
Notifications to SQS: listing status, listing issues). Same output shape,
so the source can be swapped once that exists; until then it's a day
behind Amazon.

Usage:
    python listing_alerts.py              # writes reports/alerts/, emails if SMTP set
    python listing_alerts.py --email a@b  # also mail this address
    python listing_alerts.py --date 2026-11-02   # as of that day's load
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
from collections import defaultdict
from pathlib import Path

from pipeline.paths import REPO_ROOT

ROOT = REPO_ROOT
OUT_DIR = ROOT / "reports" / "alerts"
L = "MKTPLACE_DEV.LANDING.AMAZON_LISTING_ITEMS"
S = "MKTPLACE_DEV.LANDING.AMAZON_SUPPRESSED_LISTINGS"
PIM = "PRODUCT.PRODUCT_CURATED.PRODUCT_MASTER"
SHORT_LOAD = 0.97          # today's load under 97% of yesterday's = possibly incomplete

KINDS = {  # kind -> (priority, plain label)
    "unbuyable": ("high", "Stopped being buyable"),
    "suppressed": ("high", "Newly suppressed"),
    "no_price": ("high", "Lost its price"),
    "new_error": ("medium", "New error"),
    "new_listing_error": ("medium", "New listing with an error"),
    "gone": ("medium", "Gone from the report"),
    "buyable_again": ("low", "Buyable again"),
    "listing_failed": ("medium", "Failed to list"),   # from ProductHub's Listing Fail tab, not Snowflake
    "no_asin": ("medium", "Never attached to an ASIN"),   # from ProductHub's Live listing issues tab
}
PRODUCTHUB_KINDS = ("listing_failed", "no_asin")   # listing ops: in neither team's spreadsheet

# What to do, per alert kind and per Amazon issue code: (action, who). Written from the
# messages Amazon sends with each code (the 2026-11-17 loads); anything else falls back to
# DEFAULT_ACTION. Who: Listing ops (Seller Central, feeds), Content, Images, Pricing,
# Brand & legal (Brand Registry, approvals, IP notices).
_IMG_MAIN = ("Replace the MAIN image with a compliant one: pure white background, the product "
             "filling about 85% of the frame, no text, logos, badges or pack stickers (those go on "
             "secondary images). Resubmit, then check Fix Your Products the next day.", "Images")
_ATTR = ("Fix the attribute named in the message with one of Amazon's allowed values and resubmit. Each "
         "listing shows the value we sent, the closest allowed values and Amazon's full list.",
         "Listing ops")
_BRAND_OK = ("Apply for approval to list this brand (Seller Central: Add a Product > the ASIN > "
             "Request approval, with a recent invoice from the brand or distributor), or stop "
             "offering it.", "Brand & legal")
KIND_ACTIONS = {
    "unbuyable": ("Open the listing in Seller Central (Inventory > Manage All Inventory, search the "
                  "seller SKU) and read why it isn't buyable: usually no stock at the supply source, "
                  "no price, or a listing error (see any error rows for the same SKU). Fix the cause "
                  "and check it's buyable in the next load.", "Listing ops"),
    "no_price": ("Put the price back through ProductHub, not Seller Central, as ProductHub reprices within minutes and "
                 "overwrites it. Check that the "
                 "repricer or a missing cost floor didn't remove it.", "Pricing"),
    "gone": ("Check whether it was closed on purpose (discontinued in ProductHub?). If not, relist it "
             "from the flat file with the same seller SKU.", "Listing ops"),
    "buyable_again": ("No action: this confirms an earlier fix.", ""),
    "suppressed": ("Open Seller Central > Inventory > Fix Your Products, fix what the reason says, "
                   "and resubmit.", "Listing ops"),
}
CODE_ACTIONS = {
    "13043": ("The listing was sent with a $0.00 price. Send the real price (the Northwind price or "
              "the repricer's price) on the offer, and find out why the feed had 0: usually no price "
              "or cost on file for the SKU when the listing was created.", "Pricing"),
    "100326": ("Amazon's automatic copy for another marketplace (the one in brackets: UK, BR, ...) "
               "failed. Nothing to do unless we sell there; to stop the error, take that marketplace "
               "off Build International Listings for this SKU.", "Listing ops"),
    "20000": ("Amazon couldn't download the image (the Scene7 link timed out). Check the link opens, "
              "then resend the image. If it keeps happening, raise it with the Scene7 team.", "Images"),
    "5995": ("Send the brand exactly as the detail page shows it. If ours is right (an old "
             "Northwind name where ProductHub now says Northwind), change it through Brand Registry or a "
             "Seller Support case.", "Brand & legal"),
    "18701": ("Amazon thinks the price is too high. Compare it with the price benchmark, then confirm it "
              "in ProductHub (a price override or the floor rules) or lower it there, not in Seller Central, as "
              "ProductHub overwrites a manual price within minutes.", "Pricing"),
    "18555": ("Price above the maximum price threshold. Check the price and the max-price setting "
              "on the offer; correct whichever is wrong.", "Pricing"),
    "100898": ("Make the brand identical on the parent and every child, then resubmit the "
               "variation relationship (Data discrepancies lists brand mismatches in families).",
               "Listing ops"),
    "100899": ("Two children of the family have the same size or pack value. Give each child its "
               "own value, or take the duplicate out of the family.", "Listing ops"),
    "100890": ("We aren't authorised to change this brand's variations. Needs the brand owner "
               "(Brand Registry) or a Seller Support case; for a national brand it may not be "
               "allowed at all.", "Brand & legal"),
    "100893": ("The child is missing the attribute named in the message. Add it, then resubmit the "
               "relationship.", "Listing ops"),
    "18299": _BRAND_OK, "18304": _BRAND_OK,
    "100459": ("Restricted by an Amazon policy (link in the message), usually a category that needs "
               "approval. Apply for it or remove the offer.", "Brand & legal"),
    "5886": ("This is a restricted generic ASIN. Don't list on it: create our own ASIN (with a GTIN "
             "exemption if needed).", "Listing ops"),
    "8541": ("Our data (title, brand, pack, size) contradicts the ASIN our UPC matched. Check the UPC "
             "is right; then align our attributes with the catalog, or, if ours are right, open a "
             "catalog case. Data discrepancies may already show the conflict.", "Content"),
    "8560": ("Not enough data to match or create an ASIN. Check the UPC (12 digits) or EAN "
             "(13 digits) and send the required attributes.", "Listing ops"),
    "100560": ("Amazon says the main image doesn't match the product, or the product ID is wrong. "
               "First check the ASIN really is our product for this UPC; if it is, send the right main "
               "image.", "Images"),
    "100581": _IMG_MAIN, "18027": _IMG_MAIN, "18320": _IMG_MAIN, "101156": _IMG_MAIN,
    "100238": ("One of the secondary images (the slot is named in the message, e.g. PT08) breaks Amazon's "
               "image standards. Replace or remove that image and resubmit.", "Images"),
    "100332": ("Amazon restricts this product for our account. There's no data to fix: request approval from the "
               "listing in Seller Central, or stop offering it.", "Listing ops"),
    "101058": ("Amazon found errors in this ASIN's size chart. Only the brand owner or an authorised reseller can "
               "fix it, in Seller Central's size chart tool. If we're neither, leave it to the brand.", "Listing ops"),
    "101248": ("Amazon marked this child's title and image as inconsistent with its variation family, so it wasn't "
               "added. Make the title and main image follow the family's pattern and resubmit, or appeal.", "Content"),
    "18117": ("Amazon flagged a product safety issue and blocked the listing. Account Health > Product Policy "
              "Compliance has the complaint: send the vendor's safety documents there, or stop offering it.",
              "Brand & legal"),
    "18146": ("Amazon says the listing misuses a trademark, usually another brand's name in the title, bullets or "
              "search terms. Remove it and resubmit.", "Content"),
    "18503": ("This product needs Amazon's insurance approval for our account. Request approval from the listing in "
              "Seller Central, or stop offering it.", "Listing ops"),
    "5665": ("The brand name we sent needs Amazon's approval. Check it's the right name; if it is, complete Amazon's "
             "brand approval form (the link is in Amazon's message).", "Listing ops"),
    "100900": ("Amazon didn't add this child because its product type differs from the rest of the family. "
               "Send it with the family's product type, or take it out of the family.", "Content"),
    "18977": ("Amazon flagged this listing as possibly counterfeit and removed it. Appeal in Account Health with "
              "the vendor's invoices showing it's genuine, or stop offering it.", "Brand & legal"),
    "19084": ("Amazon restricts this product for our account. There's no data to fix: request approval from the "
              "listing in Seller Central, or stop offering it.", "Listing ops"),
    "19122": ("Amazon received a copyright complaint about this listing, usually an image or text copied from "
              "someone else. Replace them with images and copy we own, or appeal in Account Health.",
              "Brand & legal"),
    "6045": ("Only the brand owner can list this brand on Amazon. Ask the brand to authorise us, or stop offering "
             "it.", "Listing ops"),
    "100589": ("The product is too small in the main image. Recrop so it fills about 85% of the "
               "frame, and resubmit.", "Images"),
    "18653": ("A protected trademark logo (named in the message) is used without authorisation. "
              "Remove it from the images and text, or send proof of authorisation.", "Brand & legal"),
    "90225": ("Item Highlights is over 125 characters. Shorten it (Review copy checks this limit: "
              "edit it there or regenerate) and resubmit.", "Content"),
    "100339": ("Amazon found HTML or other code in the field named in the message. Send that field as plain "
               "text and resubmit (the listing shows ProductHub's plain text when the field is the description).",
               "Content"),
    "100095": ("An attribute value isn't in English (for example '1팩' for Customer Package Type). "
               "Send the English value.", "Listing ops"),
    "90004205": _ATTR, "90244": _ATTR, "90248": _ATTR, "99022": _ATTR, "90114": _ATTR,
    # 2026-11-20: codes that used to fall to DEFAULT_ACTION
    "100390": ("Amazon needs compliance documents for this product (the kind is in the message, for example "
               "lithium batteries or toys). Get them from the vendor and upload them in Seller Central > "
               "Account Health > Manage Your Compliance before the deadline in the message, or the listing "
               "is removed. If we can't get them, stop offering it.", "Brand & legal"),
    "100362": ("Amazon suppressed the ASIN under its ASIN Creation policy ('sub-optimal selection': usually a "
               "near-copy of a product that already has an ASIN). Editing won't clear it: offer the product on "
               "its existing ASIN, or close this offer.", "Listing ops"),
    "18940": ("Amazon paused the offer because we canceled several orders. Check stock at the supply source; "
              "once it's reliable, click Edit on the offer in Seller Central (Manage All Inventory) to confirm "
              "and reactivate it. Only Seller Central can lift this pause.", "Listing ops"),
    "18155": ("Our price is below the minimum price set on the offer. If the price is right, lower the minimum; "
              "if not, correct the price in ProductHub.", "Pricing"),
    "18570": _BRAND_OK,
    "90220": ("A required field is missing (named in the message: Title, Product Description). Send it from "
              "our copy (Review copy has it) and resubmit.", "Content"),
    "90226": ("'Short Item Name' must be at least 11 characters. Send a longer one (the product name without "
              "the brand) and resubmit.", "Content"),
}
DEFAULT_ACTION = ("Open the listing in Seller Central > Inventory > Fix Your Products; Amazon's "
                  "message in the Detail column says what to change.", "Listing ops")


def action(a: dict) -> tuple[str, str, str]:
    """(issue code, what to do, who) for one alert. An alert `enrich` could explain carries
    its own reason code and fix (a["why_code"], a["fix"], a["who"])."""
    if a.get("why_code"):
        return a["why_code"], a["fix"], a.get("who", "")
    if a["kind"] in ("new_error", "new_listing_error"):
        code = (a.get("detail") or "").split(":", 1)[0].strip()
        return (code, *CODE_ACTIONS.get(code, DEFAULT_ACTION))
    if a["kind"] == "suppressed":
        d = (a.get("detail") or "").lower()
        if "image" in d:
            return ("suppressed: image", *_IMG_MAIN)
        return ("suppressed", *KIND_ACTIONS["suppressed"])
    return ("", *KIND_ACTIONS.get(a["kind"], DEFAULT_ACTION))


# Where in the app each problem gets fixed (the Listing alerts page turns these into buttons).
FIX_AREA = {
    **{c: "images" for c in ("20000", "100238", "100560", "100581", "18027", "18320", "101156", "100589",
                             "suppressed: image")},
    **{c: "copy" for c in ("90225", "100339", "90220", "90226", "18146")},
    **{c: "data" for c in ("8541", "5995", "8560", "100095")},
    **{c: "variation" for c in ("100898", "100899", "100890", "100893", "101248", "100900")},
    **{c: "price" for c in ("13043", "18701", "18555", "18155", "no_price")},
}


# Specifics lines that repeat the fix or what the card already shows
_NOISE = ("Fix: ", "Problem image: ", "Main image Amazon has now", "Ours: UPC", "Closest allowed: ",
          "Rule in Amazon's definition: ", "Attribute: '", "This is a dependency rule")


def _amazon_says(detail: str) -> str:
    """Amazon's message without its boilerplate ('Also refer to ...', 'Please ...', the help-page lines)."""
    d = re.sub(r"\s*(Also refer to|Please refer to|For more information|To learn more)[^.]*\.?", "", detail or "")
    return d.strip()


def brief(a: dict, photo_shown: bool = False) -> tuple[str, list[str]]:
    """(what to do, facts) for one alert, said once. The what-to-do is the most specific one we have:
    enrich's own fix, else its 'Fix:' line, else the issue code's action. Facts are only the lines
    that add something (prices, values sent and allowed, our offers, the repricer's reason)."""
    sp = list(a.get("specifics") or [])
    what = action(a)[1]
    if not a.get("why_code"):
        fix = next((x for x in sp if x.startswith("Fix: ")), None)
        if fix:
            what = fix[5:]
        elif (a.get("detail") or "").startswith("20000") and sp and sp[0].startswith("Checked now"):
            what, sp = sp[0][len("Checked now: "):], sp[1:]
    t = a.get("temp") or ({} if not is_temp(a) else {"real_sku": ""})
    if t:
        real = (f"Our real offer is {t['real_sku']}" + (f" on the {t['real_acct']} account" if t.get("real_acct") else "")
                + "." if t.get("real_sku") else "We have no other offer on this ASIN.")
        sp.insert(0, "This is a temporary offer"
                     + (f" opened on the {t['acct']} account on {t['opened']}" if t.get("acct") else "")
                     + f" to send a new image to this ASIN. {real} Close it once the image is fixed.")
        if (a.get("detail") or "").startswith("13043"):
            sp = [x for x in sp if not x.startswith("Repricer: ")]
            what = "Nothing to price: the temporary offer has no price on purpose. Close it once the image is fixed."
        elif (a.get("detail") or "").startswith("100560"):
            what = ("Amazon rejected the main image sent with this temporary offer: it doesn't match the product. "
                    "Compare ProductHub's image below with Amazon's page, and send a main image of this exact product.")
    d = a.get("detail") or ""
    m = re.match(r"100238: Your image (\w+)", d)
    if m:
        what = f"Image {m[1]} breaks Amazon's image standards. Replace or remove that image and resubmit."
    m = re.match(r"9022[56]: Value for '(.+?)' is (longer|shorter) than the allowed (maximum|minimum) \((\d+)", d)
    if m:
        what = (f"'{m[1]}' is {'over' if m[2] == 'longer' else 'under'} {m[4]} characters. "
                f"{'Shorten' if m[2] == 'longer' else 'Lengthen'} it and resubmit.")
    m = re.match(r"90220: '(.+?)' is required but missing", d)
    if m:
        what = f"'{m[1]}' is missing. Send it from our copy (Review copy has it) and resubmit."
    m = re.match(r"100390: .*?by (\d{4}-\d\d-\d\d)", d)
    if m:
        what = (f"Amazon needs {_doc_kind(d)} documents by {m[1]}, or it suppresses the ASIN. Get them from the "
                "vendor and upload them in Seller Central > Account Health > Manage Your Compliance, or stop "
                "offering it.")
    m = re.match(r"5665: Your brand (.+?) needs Amazon approval", d)
    if m:
        what = (f"The brand '{m[1]}' needs Amazon's approval. Check it's the right name; if it is, complete the "
                "brand approval form (link in Amazon's message).")
    n = re.search(r"Amazon's page now: .*? · (\d+) items", " ".join(sp))
    if (a.get("detail") or "").startswith("100560") and n and int(n[1]) > 1:
        what += (f" Amazon's page says {n[1]} items: a main image showing one unit is the likely reason it was "
                 "rejected, so show the whole pack or carton.")
    # the card and the pricing file carry the price, threshold and costs now: no pointer to the benchmark tab
    what = re.sub(r" [^.]*'Listings with a price alert' tab[^.]*\.", "", what)
    base = action(a)[0].split(":")[0]
    if fix_area(a) in ("copy", "data", "variation") or base in ATTR_CODES or base in ("90220", "90226", "100339"):
        what = re.sub(r"[,;]?\s*(?:and |then )?resubmit[^.]*\.", ".", what).replace("..", ".").rstrip()
        what += " " + RELIST
    what = what[:1].upper() + what[1:]
    if len(a.get("offers") or []) > 1:
        sp.insert(0, f"Same problem on {len(a['offers'])} of our offers on this ASIN: {', '.join(a['offers'])}.")
    if a.get("also"):
        sp.insert(0, "Amazon also reported" + (", for the same image" if _family(a) == "main image" else "")
                  + ": " + "; ".join(a["also"]) + ".")
    facts = [x for x in sp if not x.startswith(_NOISE) and not (photo_shown and x.startswith("Our photo"))]
    return what, facts


def fix_area(a: dict) -> str:
    """'images' / 'copy' / 'data' / 'variation' / 'price', or '' (Seller Central only)."""
    code = action(a)[0]
    if code in ("price above Amazon's threshold", "Amazon sells it itself", "Buy Box winner is cheaper",
                "Prime offer wins at the same price", "same price, another seller wins") or code.startswith("13043"):
        return "price"
    if code.startswith("100560: wrong ASIN") or code in ("another of our offers has the Buy Box",):
        return ""
    if code.startswith("100560"):
        return "images"
    return FIX_AREA.get(code) or FIX_AREA.get(code.split(":")[0]) or FIX_AREA.get(a["kind"], "")


def team(a: dict) -> str:
    """Which file an alert goes in: 'pricing' (price, Buy Box and offer problems: anything that stopped
    being buyable or lost its price) or 'content' (images, copy, attributes, variations, setup)."""
    if a.get("kind") in PRODUCTHUB_KINDS:   # never made it onto Amazon: listing ops, in neither file
        return "listing"
    if is_temp(a):   # image workarounds: their missing price is by design
        return "content"
    return "pricing" if fix_area(a) == "price" or a["kind"] in ("unbuyable", "no_price", "buyable_again") else "content"


# ops and the content lead, 2026-11-30: ProductHub can't update a live listing.
RELIST = "Correct it in ProductHub, then delete and re-create the listing (ProductHub can't update a live one)."
_TEMP = re.compile(r"^t\w*-.*fix", re.I)   # temp-img-fix-<ASIN>, temp-for-img-fix-, tmep-img-fix- ...


def is_temp(a: dict) -> bool:
    """A temporary offer someone opened on another seller account to push a new image to the ASIN."""
    return bool(_TEMP.match(str(a.get("sku") or "")))


def item_number(a: dict) -> str:
    """The Northwind item number for an alert: from the product master (a seller SKU can start
    with a NAV number instead: 3285825AA is item 1618004), else the seller SKU's leading
    digits (alerts made before 2026-11-17 don't carry it)."""
    if a.get("item"):
        return a["item"]
    m = re.match(r"\d{6,9}", a.get("sku") or "")
    return m.group(0) if m else ""


PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

# ProductHub is the source of truth for Amazon prices (the integrations lead, 2026-11-19): it reprices on every offer
# change, and a price typed in Seller Central is overwritten within minutes. Floors and rules: the pricing engineer.
PRODUCTHUB_NOTE = (" Make the change in ProductHub (a price override, or the floor rules), not in Seller "
               "Central, as ProductHub overwrites a manual price within minutes.")
# New or fixed images go through the creative team into Binder/PIM, and reach ProductHub and Amazon from there
# (interim route agreed 2026-11-19), not uploaded straight to Seller Central.
IMAGE_ROUTE = ""

# The group line for alerts `enrich` explained (each alert's own numbers are in its fix).
GROUP_FIX = {
    "price above Amazon's threshold": ("Amazon took the Buy Box away because our price is above its competitive "
                                       "price threshold (each listing shows its price and threshold). "
                                       "Lower the price to the threshold if the floor allows, or accept it won't "
                                       "be buyable at this price.", "Pricing"),
    "another of our offers has the Buy Box": ("Nothing lost: our other offer on the same ASIN (the same seller SKU on "
                                              "another of our seller accounts, or our FBA offer) holds the Buy Box, "
                                              "so this one shows as not buyable. Keep one offer per ASIN, or leave "
                                              "them (each listing shows our offers on its ASIN).", "Listing ops"),
    "Amazon sells it itself": ("Amazon itself holds the Buy Box below our price. Match only if the floor allows.",
                               "Pricing"),
    "Amazon sells it itself, we're not dearer": ("Amazon holds the Buy Box at our price or above: price isn't the "
                                                 "cause and lowering it won't clear it. Leave it, or offer it with "
                                                 "Prime if worth it.", "Listing ops"),
    "Buy Box winner is cheaper": ("Another seller holds the Buy Box at a lower price (each listing shows the gap). Lower to it if the floor allows.", "Pricing"),
    "SFP offer without the Prime badge": ("Seller Fulfilled Prime offers that aren't showing Prime: check the SFP "
                                          "shipping template and our SFP delivery performance.", "Listing ops"),
    "SFP offer on a shipping template that isn't Prime": (
        "Seller Fulfilled Prime offers on a shipping template that isn't Prime, so they can't show Prime (each "
        "listing shows its seller account and template). Put them back on the National Prime template in "
        "Seller Central (Manage All Inventory > Edit > Shipping template) or through the flat file.", "Listing ops"),
    "SFP offer without the Prime badge, template is Prime": (
        "Seller Fulfilled Prime offers that lost the Prime badge although the shipping template is Prime. Where "
        "our offers on two seller accounts compete for the ASIN, the Buy Box may just be with our other offer. "
        "Otherwise check the account's SFP performance in Seller Central > Settings > Seller Fulfilled Prime "
        "(on-time delivery, valid tracking, cancellations).", "Listing ops"),
    "Prime offer wins at the same price": ("A Prime offer wins at the same price; ours ships without Prime. Only a "
                                           "lower price or a faster offer wins it.", "Pricing"),
    "same price, another seller wins": ("Same price as the Buy Box; Amazon picks the other seller on delivery speed "
                                        "and seller metrics. Undercut by a cent if the floor allows, or shorten "
                                        "handling time.", "Listing ops"),
    "Buy Box disqualified (other)": ("Disqualified from the Buy Box for a reason the data doesn't give: check in "
                                     "Seller Central (or via the Seller Central API once we have it).", "Listing ops"),
    "100560: wrong ASIN for our UPC": ("Our UPC isn't the ASIN's: the listing is matched to a different product. "
                                       "Fix the ASIN match; a new image won't help.", "Listing ops"),
    "100560: right ASIN, image rejected": ("Same UPC, right product: Amazon rejects the main image itself. Send our "
                                           "product photo (or a cleaned one).", "Images"),
    "no stock": ("Quantity is 0 on every channel: restock or check the inventory feed.", "Listing ops"),
    "13043: no delivery cost in cost to serve": ("The repricer can't price these: cost to serve has no delivery "
                                                 "cost for their fulfillment mode. The benchmark's 'Listings with a "
                                                 "price alert' tab has estimated ranges meanwhile.", "Pricing"),
    "13043: repricer didn't send its price": ("The repricer has a price for these but didn't send it "
                                              "(PRICE_UNCHANGED) while Amazon shows $0.00. Ask the repricer's "
                                              "owners to republish.", "Pricing"),
}


# ProductHub's "Listing Fail" tab (2026-11-30): SKUs ProductHub tried to list on Amazon and couldn't. Amazon
# never created these offers, so nothing about them reaches Snowflake. The tab's own request, which
# answers on the VPN without a sign-in (like the product API). No export in ProductHub.
PRODUCTHUB_PIPELINE = "https://producthub.internal.example/merc/app/api/v1/sku-pipeline"
# code -> (short problem, what to do; {acct} is the account). ASIN_ALREADY_LISTED is ProductHub's own rule
# (one ASIN on one of our accounts), not Amazon's: the product is live already, so it's a count, not a row.
FAIL_ACTIONS = {
    "ASIN_APPROVAL_REQUIRED": (
        "Amazon approval needed to list",
        "Amazon needs approval for this brand or category on the {acct} account. In Seller Central "
        "({acct}): Catalog > Add Products, search the ASIN, and click 'Apply to sell'. If it isn't worth "
        "applying for, block the SKU for {acct} in ProductHub so it stops being retried."),
    "ASIN_NOT_ELIGIBLE": (
        "not eligible on this account",
        "Amazon says this ASIN can never be sold on the {acct} account. Block the SKU for {acct} in "
        "ProductHub so it stops being retried."),
    "": (
        "ProductHub couldn't read Amazon's reply",
        "ProductHub failed reading Amazon's catalog reply when it tried to list this. Resubmit it in ProductHub; "
        "if it fails again, raise it with the ProductHub team."),
}


# ProductHub's listing failures, said for the whole group (each listing names its own account)
GROUP_FIX.update({short: (fix.replace("the {acct} account", "the account shown").replace(" ({acct})", "")
                          .replace("for {acct}", "for that account"), "Listing ops")
                  for short, fix in FAIL_ACTIONS.values()})


def action_groups(res: dict) -> list[dict]:
    """One row per (priority, what happened, issue code): the to-do list, high first, then the
    most own-brand listings."""
    g: dict[tuple, dict] = {}
    for a in res["alerts"]:
        code, what, who = action(a)
        what, who = GROUP_FIX.get(code, (what, who))
        if fix_area(a) == "price":
            what = re.sub(r" [^.]*'Listings with a price alert' tab[^.]*\.", "", what)
            what = what.rstrip() + " Open a listing to see its benchmark, or to run one." + ("" if "ProductHub" in what else PRODUCTHUB_NOTE)
        k = (a["priority"], a["label"], code)
        r = g.setdefault(k, {"priority": a["priority"], "label": a["label"], "code": code,
                             "action": what, "who": who or "", "n": 0, "own": 0, "example": a.get("detail", ""),
                             "skus": [], "worked": ""})
        r["n"] += 1
        r["own"] += bool(a.get("own_brand"))
        r["skus"].append(a["sku"])
        # one worked example: the first own-brand listing with specifics, else the first with any
        if (a.get("specifics") or a.get("why_code")) and (not r["worked"] or (a.get("own_brand") and not r.get("_own"))):
            w, facts = brief(a)
            r["worked"] = f"{a['sku']}: " + " | ".join(([w] if w != r["action"] else []) + facts)
            r["_own"] = bool(a.get("own_brand"))
    for r in g.values():
        r["stage"] = stage(r["code"])
    return sorted(g.values(), key=lambda r: (PRIORITY_ORDER[r["priority"]], r["stage"] == "Monitor", -r["own"], -r["n"]))


# The daily status in AMAZON_LISTING_ITEMS flaps. Measured 2026-11-03
# over the last 10 loads: only 655 listings were BUYABLE on all 10 days,
# and most buyable listings show one or two DISCOVERABLE days with no
# change in price, stock or issues (a paper SKU alternated every single
# day). The catalog-wide BUYABLE count swings 22,600 -> 31,700 between
# consecutive loads, so thousands flip together. A one-day comparison
# flagged 7,751 "stopped being buyable"; "buyable on 5 of the earlier
# loads, not on the last 2" still flagged 1,020, with random patterns
# like 1100111000. What separates a real change from the flicker is a
# listing that was STEADY: the old state on every earlier load in the
# window, the new state on the last HOLD loads (59 down, 94 back up on
# 2026-11-03). Flapping listings are therefore not alerted at all; that
# is a limit of this source, and why SQS notifications are the real fix.
WINDOW = 10        # loads looked at
HOLD = 2           # the new state must hold for this many latest loads


def _last_dates(cur, table: str, on: str | None, n: int) -> list:
    q = f"select distinct report_date from {table}"
    if on:
        cur.execute(q + " where report_date <= %s order by 1 desc limit %s", (on, n))
    else:
        cur.execute(q + " order by 1 desc limit %s", (n,))
    return sorted(r[0] for r in cur.fetchall())


def pull(on: str | None = None) -> dict:
    from pipeline.images import batch_runner
    batch_runner._load_env()
    from pipeline.providers import sqp_snowflake
    con = sqp_snowflake.connect()
    cur = con.cursor()
    dates = _last_dates(cur, L, on, WINDOW)
    inlist = ",".join("'%s'" % d for d in dates)
    cur.execute(f"""
        select sku, report_date, any_value(asin), any_value(item_name),
               max(iff(status = 'BUYABLE', 1, 0)), any_value(status), max(offer_price_amount)
        from {L} where report_date in ({inlist}) group by 1, 2""")
    hist = defaultdict(dict)                 # sku -> {date: row}
    for sku, d, asin, name, buy, status, price in cur.fetchall():
        hist[sku][d] = {"asin": asin, "name": name, "buyable": buy, "status": status,
                        "price": price}
    cur.execute(f"""
        select sku, issue_code, min(report_date), max(report_date), max_by(left(issue_message, 2000), report_date)
        from {L} where report_date in ({inlist}) and issue_severity = 'ERROR'
        group by 1, 2""")
    errs = [dict(zip(("sku", "code", "first", "last", "msg"), r)) for r in cur.fetchall()]
    sdates = _last_dates(cur, S, on, 8)
    sin = ",".join("'%s'" % d for d in sdates)
    cur.execute(f"""
        select sku, reason, left(issue_description, 2000), min(report_date), max(report_date),
               any_value(asin), any_value(status), any_value(product_name)
        from {S} where report_date in ({sin}) group by 1, 2, 3""")
    sup = [dict(zip(("sku", "reason", "issue", "first", "last", "asin", "status", "name"), r))
           for r in cur.fetchall()]
    sizes = {d: 0 for d in dates}
    for rows in hist.values():
        for d in rows:
            sizes[d] += 1
    # Own brand or not (the content lead, 2026-11-06: own brand is the focus). The seller SKU starts
    # with the Northwind SKU or a NAV item number, as in syndication_snowflake.
    cur.execute(f"""
        with i as (select distinct regexp_substr(sku, '^[0-9]+') item from {L}
                   where report_date in ({inlist}) and regexp_substr(sku, '^[0-9]+') is not null),
        m as (select i.item, p.own_brand_ind, p.brand_nm, p.sku_num from i join {PIM} p
                on p.product_source_cd = 'CORP' and to_varchar(p.sku_num) = i.item
              union all
              select i.item, p.own_brand_ind, p.brand_nm, p.sku_num from i join {PIM} p
                on p.product_source_cd = 'CORP' and p.sku_num is not null and p.nav_int_item_num = i.item)
        select item, max(iff(own_brand_ind = 'Y', 1, 0)), any_value(brand_nm), min(to_varchar(sku_num))
        from m group by 1""")
    brands = {item: {"own": bool(own), "brand": brand or "", "item": northwind or ""}
              for item, own, brand, northwind in cur.fetchall()}
    con.close()
    return {"dates": dates, "hist": hist, "errs": errs, "sup_dates": sdates, "sup": sup,
            "sizes": sizes, "brands": brands}


# For seller SKUs the product master doesn't have (NAV numbers with a suffix, multipack
# parents): 76 of 749 alerts on 2026-11-13, most of them plainly ours by name.
OWN_NAME = re.compile(r"^(northwind|Northwind|coastwide|perk\b|pick me up|union & scale|nxt technologies|"
                      r"true clear|better binder)", re.I)


def _brand(p: dict, sku: str, name: str = "") -> dict:
    """{"own": True/False/None, "brand"} for a seller SKU: the product master's own-brand flag,
    else the product name; None when neither says."""
    m = re.match(r"[0-9]+", sku or "")
    b = (p.get("brands") or {}).get(m.group(0) if m else "")
    if b:
        return b
    n = OWN_NAME.match(name or "")
    return {"own": True, "brand": n.group(0).title() + " (by name)"} if n else {"own": None, "brand": ""}


def diff(p: dict) -> dict:
    dates = p["dates"]
    t, y = dates[-1], dates[-2]
    hold, rest = dates[-HOLD:], dates[:-HOLD]
    alerts = []

    def add(kind, sku, row, detail):
        pr, label = KINDS[kind]
        b = _brand(p, sku, (row or {}).get("name") or "")
        alerts.append({"kind": kind, "label": label, "priority": pr, "sku": sku,
                       "asin": (row or {}).get("asin") or "", "product": (row or {}).get("name") or "",
                       "detail": detail, "own_brand": b["own"], "brand": b["brand"],
                       "item": b.get("item") or ""})

    sizes = p["sizes"]
    short = sizes[t] < SHORT_LOAD * sizes[y]
    gone_n = 0
    for sku, h in p["hist"].items():
        cur = h.get(t)
        seen_hold = [h.get(d) for d in hold]
        seen_rest = [h[d] for d in rest if d in h]
        steady = len(seen_rest) == len(rest)        # in every earlier load
        if cur is None:
            # missing from every recent load after being in all the earlier ones
            if all(x is None for x in seen_hold) and steady:
                gone_n += 1
                if not short:
                    add("gone", sku, seen_rest[-1], f"In {len(seen_rest)} of the earlier "
                        f"{len(rest)} loads, missing from the last {HOLD}.")
            continue
        if any(x is None for x in seen_hold) or not steady:
            continue
        b_rest = sum(x["buyable"] for x in seen_rest)
        if not any(x["buyable"] for x in seen_hold) and b_rest == len(rest):
            add("unbuyable", sku, cur, f"BUYABLE on {b_rest} of the {len(seen_rest)} loads "
                f"before, {cur['status'] or 'no status'} on the last {HOLD}.")
        elif all(x["buyable"] for x in seen_hold) and b_rest == 0:
            add("buyable_again", sku, cur, f"Not buyable on {len(seen_rest) - b_rest} of the "
                f"{len(seen_rest)} loads before, BUYABLE on the last {HOLD}.")
        priced = [x for x in seen_rest if x["price"]]
        if len(priced) == len(rest) and not any(x["price"] for x in seen_hold):
            add("no_price", sku, cur, f"Had a price (${priced[-1]['price']:.2f}) before, "
                f"none on the last {HOLD} loads.")

    for e in p["errs"]:
        # first seen in the hold period, still there today, absent before it
        if e["first"] >= hold[0] and e["last"] == t and e["sku"] in p["hist"]:
            h = p["hist"][e["sku"]]
            existed = any(d in h for d in rest)
            add("new_error" if existed else "new_listing_error", e["sku"], h.get(t),
                f"{e['code']}: {e['msg']}")

    st = p["sup_dates"][-1]
    for r in p["sup"]:
        if r["first"] == st and len(p["sup_dates"]) > 1:
            add("suppressed", r["sku"], r, f"{r['status']}: {r['reason']}. {r['issue'] or ''}".strip())

    alerts.sort(key=lambda a: (PRIORITY_ORDER[a["priority"]], not a["own_brand"], a["kind"],
                               action(a)[0], a["sku"]))
    counts, own_counts = defaultdict(int), defaultdict(int)
    for a in alerts:
        counts[a["kind"]] += 1
        if a["own_brand"]:
            own_counts[a["kind"]] += 1
    return {"today": str(t), "prev": str(y), "window": [str(d) for d in dates],
            "listings_today": sizes[t], "listings_prev": sizes[y],
            "short_load": short, "gone_not_itemised": gone_n if short else 0,
            "counts": dict(counts), "own_counts": dict(own_counts), "alerts": alerts,
            "made": datetime.datetime.now().isoformat(timespec="seconds")}


def latest() -> Path | None:
    files = sorted(OUT_DIR.glob("listing_alerts_*.json"))
    return files[-1] if files else None


def summary_lines(res: dict) -> list[str]:
    out = [f"Amazon listing changes as of {res['today']} "
           f"({res['listings_today']:,} listings, {res['listings_prev']:,} the load before). "
           f"A change counts when a listing was steady for {WINDOW - HOLD} loads and "
           f"then changed on the last {HOLD}; listings whose status flickers day to day "
           "aren't alerted."]
    own = res.get("own_counts")
    for kind, (pr, label) in KINDS.items():
        n = res["counts"].get(kind, 0)
        if n:
            out.append(f"  {label}: {own.get(kind, 0):,} own brand, {n:,} in all" if own is not None
                       else f"  {label}: {n:,}")
    if res["short_load"]:
        out.append(f"  Today's load is {res['listings_prev'] - res['listings_today']:,} listings "
                   "short of yesterday's, so it may be incomplete; missing listings are "
                   f"counted ({res['gone_not_itemised']:,}) but not listed one by one.")
    if len(out) == 1:
        out.append("  No changes.")
    return out


# A few words per issue code, for table cells (the full message and fix are on the listing's card)
SHORT = {
    "100560": "main image doesn't match the product", "18320": "main image missing or wrong",
    "suppressed: image": "suppressed: main image", "20000": "image download timed out",
    "100238": "image breaks Amazon's standards", "100589": "product too small in main image",
    "100581": "text on the main image", "18027": "text on the main image", "101156": "main image rejected",
    "100898": "brand differs within the family", "100899": "two children with the same values",
    "100893": "child missing a variation attribute", "101248": "child's title or image inconsistent",
    "100890": "variation not accepted", "8541": "our data contradicts Amazon's catalog",
    "5995": "brand can't be changed", "18299": "brand approval needed", "18304": "brand approval needed",
    "5665": "brand approval needed", "18503": "insurance approval needed", "18117": "product safety issue",
    "18146": "trademark misuse", "100332": "listing restricted", "100362": "suppressed: ASIN creation policy",
    "101058": "size chart errors", "100326": "translation to another marketplace failed",
    "90220": "required field missing", "90225": "value too long", "90226": "value too short",
    "90244": "value not accepted", "90248": "value conflicts with another field",
    "90004205": "value conflicts with another field", "99022": "unit missing", "100095": "value not in English",
    "100339": "HTML in a field", "100390": "compliance documents needed", "13043": "price not accepted",
    "18555": "price higher than expected", "18701": "flagged as a high-price error",
    "18155": "price below the offer's minimum", "100900": "child's product type differs from the family",
    "18977": "flagged as counterfeit", "19084": "listing restricted", "19122": "copyright complaint",
    "6045": "only the brand owner can list it", "99016": "too many values for one field", "8560": "not enough data to match an ASIN",
}


# the content lead, 2026-11-30: these already have tickets (Stacey, ops) or wait on Amazon or the brand.
# Watch the count go down rather than act on each listing.
MONITOR = {"18299", "18304", "5665", "6045", "18503", "100332", "19084", "100390", "18117", "18977",
           "19122", "100362", "101058", "100326"}


def stage(code: str) -> str:
    """'Act now' or 'Monitor' for an issue code (enrich's own codes keep their base, e.g. '100390: toy ...')."""
    return "Monitor" if code.split(":")[0] in MONITOR else "Act now"


def trend_text(res: dict, code: str) -> str:
    t = (res.get("trend") or {}).get(code.split(":")[0])
    return f"{t[0]:,} → {t[1]:,}" if t else ""


def short_problem(code: str, label: str = "") -> str:
    """'main image doesn't match the product (100560)', 'value not accepted: Unit Count (90244)'."""
    if not code:
        return label
    base, _, extra = code.partition(": ")
    if base == "100390":
        return f"{extra or 'compliance documents'} needed (100390)"
    if base in SHORT:
        return f"{SHORT[base]}{': ' + extra if extra else ''}" + (f" ({base})" if base[0].isdigit() else "")
    return code   # enrich's own reason, already words ("price above Amazon's threshold")


# Amazon raises several codes for one bad main image (18320 "missing", 100560 "doesn't match", the
# suppression), and one alert per offer: the same ASIN shows up once per seller account and code.
MAIN_IMAGE = ("100560", "suppressed: image", "18320", "100581", "18027", "101156", "100589")


def _family(a: dict) -> str:
    code = action(a)[0]
    base = code.split(":")[0]
    if base in ("18555", "18701"):
        return "price too high"
    return "main image" if base in MAIN_IMAGE or code in MAIN_IMAGE else code


def merge_same_asin(alerts: list[dict]) -> list[dict]:
    """One alert per ASIN and problem: other offers of ours on the same ASIN and the other codes Amazon
    raised for the same main image are folded into the first (most specific) one, as a["offers"] and
    a["also"]. Order and priority (the highest) are kept."""
    rank = {c: i for i, c in enumerate(MAIN_IMAGE)}
    out, seen = [], {}
    for a in sorted(alerts, key=lambda a: (PRIORITY_ORDER[a["priority"]],
                                            rank.get(action(a)[0].split(":")[0], 99))):
        if not a.get("asin"):
            out.append(a)
            continue
        k = (a["asin"], _family(a))
        if k not in seen:
            m = {**a, "offers": [a["sku"]], "also": []}
            seen[k] = m
            out.append(m)
            continue
        m = seen[k]
        if a["sku"] not in m["offers"]:
            m["offers"].append(a["sku"])
        sp = short_problem(action(a)[0], a["label"])
        if sp != short_problem(action(m)[0], m["label"]) and sp not in m["also"] and _family(a) == _family(m):
            m["also"].append(sp)
    return out


def _what(r: dict) -> str:
    """'New listing with an error (13043: 0.00 is not accepted as price...)', shortened."""
    if not r["code"]:
        return r["label"]
    if not r["code"][0].isdigit() or ": " in r["code"]:
        return f"{r['label']} ({r['code']})"
    msg = (r["example"] or "").split(":", 1)[-1].strip()
    msg = re.sub(r"\s*(at\s+)?https?://\S+", "", msg).strip()
    msg = msg if len(msg) <= 80 else msg[:77].rsplit(" ", 1)[0] + "..."
    return f"{r['label']} ({r['code']}: {msg})" if r["code"][0].isdigit() else f"{r['label']} ({r['code']})"


def email_lines(res: dict, per_priority: int = 8, national: int = 3) -> list[str]:
    """The email: grouped high / medium / low, each problem with its count and what to do.
    Within a priority: the problems that touch own-brand listings (most first), then the
    `national` biggest that touch only national brands, so a large one isn't hidden."""
    out = [summary_lines(res)[0]]
    groups = action_groups(res)
    if not groups:
        return out + ["  No changes."]
    for pr in ("high", "medium", "low"):
        rows = [r for r in groups if r["priority"] == pr]
        if not rows:
            continue
        n, own = sum(r["n"] for r in rows), sum(r["own"] for r in rows)
        out += ["", f"{pr.upper()} PRIORITY: {n:,} listings ({own:,} own brand)"]
        show = [r for r in rows if r["own"]][:per_priority]
        show += sorted((r for r in rows if not r["own"]), key=lambda r: -r["n"])[:national]
        for r in show:
            who = "own brand" if r["own"] else "national brands only"
            out.append(f"- {r['n']:,} ({r['own']:,} own brand): {_what(r)}" if r["own"]
                       else f"- {r['n']:,} ({who}): {_what(r)}")
            out.append(f"    What to do: {r['action']}")
            ex = next((a for a in res["alerts"] if (a.get("specifics") or a.get("why_code"))
                       and (a["priority"], a["label"], action(a)[0])
                       == (r["priority"], r["label"], r["code"]) and (a.get("own_brand") or not r["own"])), None)
            if ex:
                eg = (ex["fix"] if ex.get("why_code") and ex["fix"] != r["action"] and ex["kind"] != "listing_failed"
                      else (ex.get("specifics") or [""])[0])
                if eg:
                    out.append(f"    For example {ex['sku']}: " + eg[:300])
        rest = [r for r in rows if r not in show]
        if rest:
            out.append(f"- {len(rest)} more problem types, {sum(r['n'] for r in rest):,} listings "
                       f"({sum(r['own'] for r in rest):,} own brand): see the Actions tab")
    if listing_fail_note(res):
        out += ["", listing_fail_note(res)]
    if res["short_load"]:
        out += ["", summary_lines(res)[-1].strip()]
    return out


def write_xlsx(res: dict, path: Path, only: str | None = None) -> Path:
    """only='price': just the alerts fixed by a price change (the pricing engineer's team); only='content': the rest
    (the content lead's content team). None: everything."""
    if only:
        res = {**res, "alerts": [a for a in res["alerts"] if team(a) == ("pricing" if only == "price" else "content")]}
    res = {**res, "alerts": merge_same_asin(res["alerts"])}
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    wb = Workbook()
    from openpyxl.styles import Alignment
    fill = {"high": "F8D7DA", "medium": "FFF3CD", "low": "D4EDDA"}
    wrap = Alignment(wrap_text=True, vertical="top")
    ws = wb.active
    ws.title = "Actions"
    ws.append(["Priority", "Act or monitor", "Problem", "Listings", "Own brand", "What to do",
               "Worked example (one listing, with its details)", "Seller SKUs",
               "All listings with this issue, a week ago → now"])
    for r in action_groups(res):
        skus = r["skus"]
        if only:  # sent on its own: no pointers to a tab of the benchmark file
            import re
            r["action"] = re.sub(r" [^.]*'Listings with a price alert' tab[^.]*\.", "", r["action"])
        ws.append([r["priority"], r["stage"], short_problem(r["code"], r["label"]), r["n"], r["own"], r["action"],
                   r["worked"], ", ".join(skus[:25]) + (f" ... and {len(skus) - 25} more (Alerts tab)" if len(skus) > 25 else ""),
                   trend_text(res, r["code"]) if r["stage"] == "Monitor" else ""])
        ws.cell(ws.max_row, 1).fill = PatternFill("solid", fgColor=fill[r["priority"]])
        for col in (3, 6, 7, 8):
            ws.cell(ws.max_row, col).alignment = wrap
    for c in ws[1]:
        c.font = Font(bold=True)
    for col, w in zip("ABCDEFGHI", (9, 12, 45, 8, 9, 70, 90, 40, 16)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    ws = wb.create_sheet("Alerts")
    ws.append(["Priority", "What happened", "Issue code", "Own brand", "Brand", "Seller SKU", "Account", "ASIN",
               "Product", "Detail", "What to do", "Specifics", "Multipack"])
    yn = {True: "Yes", False: "No", None: "Not in product master"}
    for a in res["alerts"]:  # high first, own brand first within it (diff sorts them)
        code = action(a)[0]
        what, facts = brief(a)
        ws.append([a["priority"], a["label"], code, yn[a.get("own_brand")], a.get("brand", ""), a["sku"],
                   ", ".join(a.get("accounts") or []), a["asin"], a["product"], _amazon_says(a["detail"]), what,
                   "\n".join(facts),
                   "Yes" if a.get("multipack") else ""])
        ws.cell(ws.max_row, 1).fill = PatternFill("solid", fgColor=fill[a["priority"]])
    for c in ws[1]:
        c.font = Font(bold=True)
    for col, w in zip("ABCDEFGHIJKLM", (9, 22, 14, 10, 18, 18, 10, 13, 60, 90, 70, 80, 9)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    s = wb.create_sheet("Read me", 0)
    kind = {"price": "pricing", "content": "content"}.get(only, "")
    read = [f"Amazon listing alerts{', ' + kind if kind else ''}, {res['today']}", "",
            "A snapshot of Listing alerts in the app (Listing content > Listing alerts). The app always has the latest list.",
            ] + ({"price": ["Only price and offer alerts: prices (changed in ProductHub), Buy Box, duplicate offers, shipping "
                            "templates. Content alerts are in a separate file."],
                  "content": ["Only content alerts (images, copy, attributes, variations, listing setup). Price and offer "
                              "alerts (Buy Box, prices) are in a separate file for the pricing team."]}.get(only, [])) + [
            "", "Tabs",
            "   Actions: one row per problem, with the number of listings, how many are own brand, and what to do. Start here.",
            "      Act now: fix these. Monitor: tickets are usually open already, or it waits on Amazon or the brand;",
            "      watch the count go down (last column: all our listings with that issue, a week ago and now).",
            "   Alerts: one row per listing, with Amazon's message and what to do. Specifics has the details for that listing.",
            "", "Priority",
            *[line for pr, line in (("high", "   High: the listing can't sell."),
                                    ("medium", "   Medium: Amazon reported an error. The listing may still sell."),
                                    ("low", "   Low: buyable again. No action needed."))
              if any(a["priority"] == pr for a in res["alerts"])],
            "", "Timing",
            f"   Alerts are about two days behind Amazon. A change counts only after it holds for {HOLD} daily loads,",
            "   because Amazon's status flickers for thousands of listings every day."]
    for line in read:
        s.append([line])
    s["A1"].font = Font(bold=True, size=13)
    s.column_dimensions["A"].width = 120
    wb.active = 0
    wb.save(path)
    return path


def email(res: dict, to: str, xlsx: Path) -> tuple[bool, str]:
    """Best effort, same SMTP settings as batch_runner.notify."""
    import smtplib
    from email.message import EmailMessage
    host = os.environ.get("SMTP_HOST")
    if not host:
        return False, "SMTP_HOST not set (see .env.example)"
    hi = sum(n for k, n in res["counts"].items() if KINDS[k][0] == "high")
    msg = EmailMessage()
    msg["Subject"] = f"Amazon listing alerts {res['today']}: {hi} high priority"
    msg["From"] = os.environ.get("SMTP_FROM", os.environ.get("SMTP_USER", "noreply@localhost"))
    msg["To"] = to
    msg.set_content("\n".join(summary_lines(res))
                    + "\n\nThe full list is attached, and in the app under "
                      "Listing content > Listing alerts.\n")
    msg.add_attachment(xlsx.read_bytes(), maintype="application",
                       subtype="vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                       filename=xlsx.name)
    try:
        with smtplib.SMTP(host, int(os.environ.get("SMTP_PORT", "587")), timeout=30) as smtp:
            smtp.starttls()
            user, pw = os.environ.get("SMTP_USER"), os.environ.get("SMTP_PASSWORD")
            if user and pw:
                smtp.login(user, pw)
            smtp.send_message(msg)
        return True, f"sent to {to}"
    except Exception as e:
        return False, f"email failed: {e}"


# ---------------------------------------------------------------- specifics per alert
# What the reports alone don't say, from data already in Snowflake (no Seller Central login):
# the repricer's pricing health for listings that stopped being buyable (Amazon's Buy Box
# disqualification and the competitive price threshold), the image Amazon has now and whether
# the listing is a multipack for image errors, Amazon's allowed values for attribute errors
# (its product type definitions), and the repricer's reason and range for price errors.

PRICING_LOG = "MKTPLACE_DEV.LANDING.SC_PRODUCTHUB_PRICING_DATA"
PTD = "EDH_QA.MKTPLACE.AMAZON_PRODUCT_TYPE_DEFINITIONS"
# Amazon's All Listings report, per seller account (fap, moi, sbs, hit): which of our offers sit on an
# ASIN, and each offer's shipping template (MERCHANT_SHIPPING_GROUP), daily.
ALL_LISTINGS = "MKTPLACE_DEV.LANDING.AMAZON_ALL_LISTINGS"


def _is_prime_template(t) -> bool:
    return "prime" in str(t or "").lower()


def _template_story(hist: dict) -> tuple[list, list]:
    """From {account: [(date, template), ...]} (oldest first): (accounts whose current template isn't a
    Prime one, as (acct, now, before, since)), (accounts whose template changed, same tuple)."""
    nonprime, changed = [], []
    for acct, seq in sorted(hist.items()):
        now = seq[-1][1]
        before, since = None, None
        for d, t in reversed(seq):
            if t != now:
                before = t
                break
            since = d
        row = (acct, now, before, since)
        if not _is_prime_template(now):
            nonprime.append(row)
        elif before is not None:
            changed.append(row)
    return nonprime, changed


def _doc_kind(detail: str) -> str:
    m = re.search(r"documents related to (\S+?)[.,]?\s", detail or "")
    raw = (m.group(1) if m else "").lower()
    for k, name in (("lithium", "lithium battery"), ("coin", "button or coin battery"), ("toy", "toy safety"),
                    ("chidlren", "children's product"), ("children", "children's product"), ("pesticide", "pesticide"),
                    ("hazmat", "hazmat"), ("food", "food safety")):
        if k in raw:
            return name
    return re.sub(r"^(ps_)?(dv_)?|_us$", "", raw).replace("_", " ") or "compliance"
_IN = "(select value::string from table(flatten(input => parse_json(%s))))"
CATALOG = "MKTPLACE_DEV.LANDING.AMAZON_CATALOG_ITEMS_ALL_ATTRIBUTES"
CATALOG_CODES = {"5995", "8541", "100898", "100899", "100893", "18653", "18299", "18304", "100560"}
ATTR_CODES = {"90244", "90004205", "90248", "99022", "90114", "100095", "90225"}
IMAGE_CODES = {"20000", "100560", "100581", "18027", "18320", "101156", "100589", "suppressed: image"}


def _attr_name(msg: str) -> str:
    """The attribute an Amazon message is about ("... for attribute 'Battery'", "... you entered
    for Is Used Where.", "Value for 'Item Highlight' ...", "attribute 'Customer Package Type'")."""
    for pat in (r"attribute '([^']+)'", r"for the attribute '([^']+)'", r"Value for '([^']+)'",
                r"entered for ([A-Z][\w /&-]+?)\. ", r"field '[^']+' for the attribute '([^']+)'"):
        m = re.search(pat, msg or "")
        if m:
            return m.group(1).strip()
    return ""


def _enums(node, out: list) -> list:
    """Every enum value under a schema node, in order, once."""
    if isinstance(node, dict):
        for v in node.get("enum") or []:
            if v not in out:
                out.append(v)
        for k, v in node.items():
            if k != "enum":
                _enums(v, out)
    elif isinstance(node, list):
        for v in node:
            _enums(v, out)
    return out


def allowed_values(schema: dict, attr: str) -> tuple[str, list, str]:
    """(property key, allowed values, Amazon's description) for an attribute's display name in a
    product type schema; ('', [], '') when it isn't there."""
    want = attr.strip().lower()
    for key, prop in (schema.get("properties") or {}).items():
        titles = {str(prop.get("title", "")).lower(), key.lower(), key.replace("_", " ").lower()}
        if want in titles or want.replace(" ", "_") == key:
            return key, _enums(prop, []), prop.get("description", "")
    return "", [], ""


def _sent_value(msg: str) -> str:
    """The value Amazon rejected, when the message quotes it."""
    for pat in (r"accept the (.+?) you entered", r"the '([^']+)' on the field", r"[Tt]he value '([^']+)'",
                r"Value '([^']+)'"):
        m = re.search(pat, msg or "")
        if m:
            return m.group(1).strip()
    return ""


_PRODUCTHUB_IMG: dict[str, dict] = {}


def _producthub_images(item: str) -> dict:
    """What ProductHub sends Amazon for this item: {'producthub_main': url, 'producthub_more': [urls]}. Needs the VPN."""
    if not item:
        return {}
    if item not in _PRODUCTHUB_IMG:
        try:
            import requests
            d = requests.get(f"https://producthub.internal.example/merc/app/api/products/{item}", timeout=15).json()
            mi = d.get("marketplaceImages") or {}
            _PRODUCTHUB_IMG[item] = {"producthub_main": mi.get("amazonPrimary") or d.get("primaryImage") or "",
                                 "producthub_more": list((mi.get("amazonSecondary") or {}).values())}
        except Exception:
            _PRODUCTHUB_IMG[item] = {}
    return _PRODUCTHUB_IMG[item]


def _link_check(url: str | None) -> str:
    """'Checked now: the link opens (200, 0.6 s).' or what went wrong."""
    if not url:
        return ""
    import time as _t

    import requests
    t0 = _t.time()
    try:
        r = requests.get(url, timeout=30)
        return (f"Checked now: the link opens ({_t.time() - t0:.1f} s), so resend the image."
                if r.ok else f"Checked now: the link returns {r.status_code}; fix the image in Scene7 first.")
    except Exception as e:
        return f"Checked now: the link failed ({e.__class__.__name__}); fix the image in Scene7 first."


def _yes(v) -> bool:
    return str(v).lower() in ("true", "1", "yes")


def _offer_facts(r: dict, li: dict) -> str:
    ours = r.get("our_landed") or r.get("price") or li.get("price")
    return (f"Our offer: {_money(ours)} ({r.get('mode') or '?'}, {'Prime' if _yes(r.get('our_prime')) else 'not Prime'}). "
            f"Buy Box: {_money(r.get('bb'))}, held by "
            + ("Amazon itself" if _yes(r.get("bb_amazon")) else "another of our seller accounts" if _yes(r.get("we_win"))
               else "another seller") + (", Prime" if _yes(r.get("bb_prime")) else ", not Prime")
            + f"; {r.get('n_offers') or '?'} Buy Box-eligible offers"
            + ("; our seller accounts compete on this ASIN" if _yes(r.get("self_comp")) else "")
            + (f". Amazon's competitive price threshold: {_money(r.get('threshold'))}." if r.get("threshold") else "."))


def _buybox_reason(r: dict, li: dict):
    """(why_code, fix, who) for a listing that stopped being buyable, from the repricer's record of
    Amazon's pricing health and the Buy Box; None when the data doesn't say."""
    pr = float(r.get("our_landed") or r.get("price") or li.get("price") or 0)
    bb, th = float(r.get("bb") or 0), float(r.get("threshold") or 0)
    if not r.get("health") and not bb:
        return ("no stock", "Quantity is 0 on every channel: restock or check the inventory feed.",
                "Listing ops") if li.get("qty") == 0 else None
    if _yes(r.get("we_win")):
        return ("another of our offers has the Buy Box",
                "Nothing is lost: our other offer on this ASIN holds the Buy Box, so this one shows as not "
                "buyable. Keep one offer per ASIN, or leave it.", "Listing ops")
    if _yes(r.get("bb_amazon")) and bb and pr <= bb + 0.005:
        return ("Amazon sells it itself, we're not dearer",
                f"Amazon itself holds the Buy Box at {_money(bb)}, and our price {_money(pr)} is the same or lower: "
                "price isn't the cause, Amazon wins its own offer on delivery speed. Lowering the price won't "
                "clear it; leave it, or offer it with Prime (FBA/SFP) if it's worth it.", "Listing ops")
    if _yes(r.get("bb_amazon")):
        return ("Amazon sells it itself",
                f"Amazon itself holds the Buy Box at {_money(bb)}" + (f", {pr / bb - 1:.0%} below us" if bb and pr > bb else "")
                + ". Match it only if the floor allows; otherwise we won't win against Amazon.", "Pricing")
    if th and pr > th:
        return ("price above Amazon's threshold",
                f"Amazon took the Buy Box away: our price {_money(pr)} is above its competitive price threshold "
                f"{_money(th)}. Lower it to {_money(th)} or less (check the floor first), or accept it won't be "
                "buyable at this price.", "Pricing")
    if bb and pr > bb + 0.01:
        return ("Buy Box winner is cheaper",
                f"The Buy Box winner charges {_money(bb)}, {pr / bb - 1:.0%} below our {_money(pr)}. Lower to "
                f"{_money(bb)} if the floor allows.", "Pricing")
    if r.get("mode") == "SFP" and not _yes(r.get("our_prime")):
        return ("SFP offer without the Prime badge",
                "This is a Seller Fulfilled Prime offer but it isn't showing Prime: check the SFP shipping "
                "template and our SFP delivery performance (on-time delivery, cancellations) in Seller Central.",
                "Listing ops")
    if _yes(r.get("bb_prime")) and not _yes(r.get("our_prime")):
        return ("Prime offer wins at the same price",
                f"A Prime offer holds the Buy Box at {_money(bb)}, the same as ours, and ours ships without "
                "Prime" + (f" ({r.get('mode')})" if r.get("mode") else "") + ". Only a lower price or a "
                "faster (Prime/FBA) offer wins it.", "Pricing")
    if bb and abs(pr - bb) <= 0.01:
        return ("same price, another seller wins",
                f"Same price as the Buy Box ({_money(bb)}); Amazon picks the other seller on delivery speed and "
                "seller metrics. Undercut by a cent if the floor allows, or shorten the handling time.",
                "Listing ops")
    return ("Buy Box disqualified (other)",
            "Amazon disqualified the offer from the Buy Box and the data doesn't say why: check the offer in "
            "Seller Central (needs the Seller Central API for this automatically).", "Listing ops")


def _conditions(schema: dict, key: str) -> list[tuple[str, list]]:
    """[(other attribute, its values)] that Amazon's schema requires before `key` takes its listed
    values: the if/then rules in allOf whose `then` names `key`."""
    out = []
    for rule in schema.get("allOf") or []:
        then = (rule.get("then") or {}).get("properties") or {}
        if key not in then:
            continue
        for field, cond in ((rule.get("if") or {}).get("properties") or {}).items():
            vals = _enums(cond, [])
            if vals:
                out.append((field, vals))
    return out


def _max_len(prop: dict):
    """maxLength of an attribute's value, when the schema sets one."""
    for path in (("items", "properties", "value", "maxLength"), ("maxLength",)):
        node = prop
        for k in path:
            node = node.get(k) if isinstance(node, dict) else None
        if node:
            return node
    return None


def _money(v) -> str:
    if v in (None, ""):
        return "?"
    return f"{'-' if float(v) < 0 else ''}${abs(float(v)):,.2f}"


def _price_lines(r: dict, li: dict, c: dict | None) -> list[str]:
    """Only when Amazon gave its threshold: the price to get back to, and what we'd make there. Without
    one the card just says so and points to the benchmark (user, 2026-11-30)."""
    f = lambda v: float(v) if v not in (None, "") else None
    thr = f(r.get("threshold"))
    if not thr:
        return []
    out = []   # the threshold and our price are already in the fix text
    if c and c.get("product_cost") is not None:
        pc, cts, fee = c["product_cost"], c.get("cost_to_serve"), c.get("referral_pct") or 0.15
        margin = thr * (1 - fee) - pc - (cts or 0)
        out.append(f"At {_money(thr)} we'd make {'' if cts is not None else 'at most '}{_money(margin)} "
                   f"({margin / thr:.0%}) after costs and the {fee:.0%} referral fee.")
    return out


def enrich(res: dict, cur=None) -> dict:
    """Add a["specifics"] (plain lines) and, where the data decides it, a["why_code"] /
    a["fix"] / a["who"] that replace the generic action. Best effort: on any failure the
    alerts keep their generic actions."""
    alerts = [a for a in res.get("alerts") or [] if a.get("kind") not in PRODUCTHUB_KINDS]  # ProductHub's, already explained
    if not alerts:
        return res
    for a in alerts:  # rerunnable: the lookups below key on the raw issue code, not an earlier pass's
        for k in ("why_code", "fix", "who", "price_facts"):
            a.pop(k, None)
    own_con = cur is None
    if own_con:
        from pipeline.providers import sqp_snowflake
        con = sqp_snowflake.connect()
        cur = con.cursor()
    try:
        skus = sorted({a["sku"] for a in alerts})
        cur.execute(f"""select sku, any_value(asin), any_value(product_type), any_value(main_image_url),
                   any_value(parent_sku), max(offer_price_amount), max(fulfillable_quantity)
            from {L} where report_date = (select max(report_date) from {L}) and sku in {_IN}
            group by 1""", (json.dumps(skus),))
        lst = {r[0]: dict(zip(("asin", "product_type", "main_image", "parent", "price", "qty"), r[1:]))
               for r in cur.fetchall()}
        cur.execute(f"""select seller_sku, rc_pricing_health_issue_type,
                   rc_pricing_health_competitive_price_threshold, b2c_price, rc_b2c_bb_winner_landed_price,
                   exception_code, exception_message, publish_decision, publish_reason,
                   pd_b2c_min_result_effective_min, pd_b2c_max_result_max, pd_b2c_final_price,
                   rc_fulfillment_method, rc_b2c_self_offer_landed_price, rc_b2c_self_offer_is_prime,
                   rc_b2c_self_buy_box_winner, rc_b2c_is_self_competition, rc_b2c_bb_winner_is_amazon_1p,
                   rc_b2c_bb_winner_is_prime, rc_b2c_number_of_buy_box_eligible_offers
            from {PRICING_LOG} where seller_sku in {_IN}
            qualify row_number() over (partition by seller_sku order by modified_on desc) = 1""",
                    (json.dumps(skus),))
        rp = {r[0]: dict(zip(("health", "threshold", "price", "bb", "exc", "exc_msg", "decision",
                              "reason", "min", "max", "final", "mode", "our_landed", "our_prime",
                              "we_win", "self_comp", "bb_amazon", "bb_prime", "n_offers"), r[1:]))
              for r in cur.fetchall()}
        temps = [a for a in alerts if is_temp(a) and a.get("asin")]
        if temps:
            cur.execute(f"""select asin1, accountid, seller_sku, status, open_date from {ALL_LISTINGS}
                where report_date = (select max(report_date) from {ALL_LISTINGS}) and asin1 in {_IN}""",
                        (json.dumps(sorted({a["asin"] for a in temps})),))
            on_asin: dict[str, list] = {}
            for asin, acct, sku, status, opened in cur.fetchall():
                on_asin.setdefault(asin, []).append((acct, sku, status, opened))
            for a in temps:
                rows = on_asin.get(a["asin"]) or []
                real = sorted((r for r in rows if not _TEMP.match(r[1])), key=lambda r: r[2] != "Active")
                mine = [r for r in rows if r[1] == a["sku"]]
                a["temp"] = {"real_sku": real[0][1] if real else "", "real_acct": real[0][0] if real else "",
                             "acct": mine[0][0] if mine else "",
                             "opened": str(mine[0][3])[:10] if mine else "", "n": sum(1 for r in rows if _TEMP.match(r[1]))}
                m = re.match(r"\d{6,9}", a["temp"]["real_sku"])
                if m and not a.get("item"):
                    a["item"] = m.group(0)
        # which seller account(s) each offer is on: the listing-items report has no account
        acc: dict[str, list] = {}
        try:
            cur.execute(f"""select seller_sku, accountid, status from {ALL_LISTINGS}
                where report_date = (select max(report_date) from {ALL_LISTINGS}) and seller_sku in {_IN}""",
                        (json.dumps(sorted({a["sku"] for a in alerts})),))
            for sku, acct, status in cur.fetchall():
                acc.setdefault(sku, []).append(f"{acct}" + ("" if status == "Active" else f" ({str(status).lower()})"))
        except Exception as e:
            print(f"  account lookup failed: {e}")
        for a in alerts:
            a["accounts"] = sorted(acc.get(a["sku"], []))
        # our costs, for every alert the pricing team gets (the benchmark's cost function)
        cost: dict[str, dict] = {}
        try:
            from pipeline.pricing import price_benchmark
            items = sorted({item_number(a) for a in alerts if team(a) == "pricing"} - {""})
            if items:
                cost = price_benchmark.costs(cur, items)
        except Exception as e:
            print(f"  cost lookup failed: {e}")
        # how many listings carry each 'monitor' issue now and a week ago (are the tickets working?)
        try:
            cur.execute(f"""select issue_code, report_date, count(distinct sku) from {L}
                where issue_severity = 'ERROR' and issue_code in {_IN} and report_date in
                  ((select max(report_date) from {L}), (select dateadd(day, -7, max(report_date)) from {L}))
                group by 1, 2""", (json.dumps(sorted(MONITOR)),))
            tr: dict[str, dict] = {}
            for code_, d, n in cur.fetchall():
                tr.setdefault(str(code_), {})[str(d)[:10]] = n
            res["trend"] = {k: [v.get(min(v)) if len(v) > 1 else 0, v[max(v)]] for k, v in tr.items()}
        except Exception as e:
            print(f"  trend lookup failed: {e}")
        cat_asins = sorted({a["asin"] for a in alerts if a.get("asin")
                            and action(a)[0] in CATALOG_CODES | IMAGE_CODES})
        items = sorted({item_number(a) for a in alerts if action(a)[0] in IMAGE_CODES} - {""})
        pim = {}
        if items:
            cur.execute(f"""select to_varchar(sku_num), upc_retail_cd, model_retail_num, image_url
                from {PIM} where product_source_cd = 'CORP' and to_varchar(sku_num) in {_IN}""",
                        (json.dumps(items),))
            pim = {r[0]: dict(zip(("upc", "model", "image"), r[1:])) for r in cur.fetchall()}
        cat = {}
        if cat_asins:
            cur.execute(f"""select asin, brand, item_name, pkg_quantity, number_of_items, unit_count, color, size,
                       model_number, upc, variation_theme
                from {CATALOG} where asin in {_IN}
                qualify row_number() over (partition by asin order by report_date desc) = 1""",
                        (json.dumps(cat_asins),))
            cat = {r[0]: dict(zip(("brand", "title", "pack qty", "number of items", "unit count", "color",
                                   "size", "model", "UPC", "variation theme"), r[1:])) for r in cur.fetchall()}
        types = sorted({(lst.get(a["sku"]) or {}).get("product_type") for a in alerts
                        if action(a)[0] in ATTR_CODES} - {None, ""})
        schemas = {}
        if types:
            cur.execute(f"""select product_type, product_type_schema from {PTD} where product_type in {_IN}
                qualify row_number() over (partition by product_type order by report_date desc) = 1""",
                        (json.dumps(types),))
            for pt, sch in cur.fetchall():
                schemas[pt] = json.loads(sch) if isinstance(sch, str) else sch
        offers: dict[str, list] = {}
        hist: dict[str, dict] = {}
        unb = [a for a in alerts if a["kind"] == "unbuyable"]
        if unb:
            try:
                cur.execute(f"""select asin1, accountid, seller_sku, fulfillment_channel, merchant_shipping_group
                    from {ALL_LISTINGS} where report_date = (select max(report_date) from {ALL_LISTINGS})
                    and status = 'Active' and asin1 in {_IN}""",
                            (json.dumps(sorted({a["asin"] for a in unb if a.get("asin")})),))
                for asin, acct, sku, ch, tm in cur.fetchall():
                    offers.setdefault(asin, []).append((acct, sku, ch, tm))
                cur.execute(f"""select seller_sku, accountid, report_date, merchant_shipping_group
                    from {ALL_LISTINGS} where report_date >= (select dateadd(day, -14, max(report_date))
                    from {ALL_LISTINGS}) and seller_sku in {_IN} order by report_date""",
                            (json.dumps(sorted({a["sku"] for a in unb})),))
                for sku, acct, d, tm in cur.fetchall():
                    hist.setdefault(sku, {}).setdefault(acct, []).append((str(d), tm))
            except Exception as e:  # best effort: the alerts keep the repricer's reason
                print(f"  all-listings lookup failed: {e}")
    finally:
        if own_con:
            con.close()
    try:
        from pipeline.copy import multipack_copy as mc
        fam_of = {c["asin"]: (r["sku"], int(p)) for r in mc.load_all() for p, c in r["packs"].items()
                  if c.get("asin")}
    except Exception:
        fam_of = {}

    for a in alerts:
        for k in ("why_code", "fix", "who", "price_facts"):  # rerunnable: start from the raw alert
            a.pop(k, None)
        code = action(a)[0]
        li, r = lst.get(a["sku"]) or {}, rp.get(a["sku"]) or {}
        sp = []
        a["main_image"] = li.get("main_image") or ""
        a["product_type"] = li.get("product_type") or ""
        fam, pack = fam_of.get(a.get("asin"), ("", 0))
        a["pack"] = pack
        # a family's 1-pack member is the single product (ProductHub's photo); only 2+ packs are ours
        a["multipack"] = pack > 1 or (not pack and "VIRTUALSKUSET" in (a["sku"] + str(li.get("parent") or "")).upper())
        if a["kind"] == "unbuyable":
            why = _buybox_reason(r, li)
            mine = offers.get(a.get("asin")) or []
            if why and why[0] == "another of our offers has the Buy Box" and offers and len(mine) <= 1:
                # the repricer's 'we win' is from its last look; with one offer of ours there's no other to win
                why = ("Buy Box disqualified (other)",
                       "The repricer last saw this offer holding the Buy Box, and it's our only active offer on "
                       "this ASIN, so our data doesn't say why it stopped being buyable. Check the listing in "
                       "Seller Central (Manage All Inventory, search the seller SKU).", "Listing ops")
            if why and why[0] == "SFP offer without the Prime badge" and a["sku"] in hist:
                nonprime, changed = _template_story(hist[a["sku"]])
                if nonprime:
                    # an account that moved off a Prime template first: that change is the likely cause
                    acct, now, before, since = sorted(nonprime, key=lambda x: not _is_prime_template(x[2]))[0]
                    why = ("SFP offer on a shipping template that isn't Prime",
                           f"On seller account {acct} this offer's shipping template is '{now}'"
                           + (f" (since {since}; before that '{before}')" if before else "")
                           + ", which isn't a Prime template, so the offer can't show Prime. "
                           + (f"Put it back on the '{before}' template" if _is_prime_template(before)
                              else "Move it to the National Prime template")
                           + " in Seller Central (Manage All Inventory > Edit > Shipping template) or through "
                           "the flat file's merchant_shipping_group.", "Listing ops")
                else:
                    accts = sorted(hist[a["sku"]])
                    why = ("SFP offer without the Prime badge, template is Prime",
                           f"The shipping template is Prime ('{hist[a['sku']][accts[0]][-1][1]}') on "
                           f"{', '.join(accts)}, so the template isn't the cause."
                           + (f" Our offers on {len(mine)} seller accounts compete for this ASIN at the same "
                              "price, so the Buy Box may simply be with our other offer." if len(mine) > 1 else "")
                           + " Otherwise the Prime badge depends on the account's SFP performance: check Seller "
                           "Central > Settings > Seller Fulfilled Prime (on-time delivery, valid tracking, "
                           "cancellations).", "Listing ops")
                for acct, now, before, since in changed:
                    sp.append(f"Shipping template on {acct}: '{now}' since {since} (was '{before}').")
            if len(mine) > 1:
                sp.append("Our active offers on this ASIN: " + "; ".join(
                    f"account {acct} {sku} ({'FBA' if 'AMAZON' in str(ch).upper() else 'merchant'}"
                    + (f", template '{tm}'" if tm else "") + ")" for acct, sku, ch, tm in sorted(mine)) + ".")
            if why:
                a.update(why_code=why[0], fix=why[1], who=why[2])
            if r.get("health") or r.get("bb"):
                sp.append(_offer_facts(r, li))
        elif code in IMAGE_CODES:
            m = re.search(r"-(\d+)PK\b", str((cat.get(a.get("asin")) or {}).get("model") or ""), re.I)
            if not a["multipack"] and m and int(m.group(1)) > 1:
                a["multipack"], pack = True, int(m.group(1))
                a["pack"] = pack
            which = "main image" if ("main" in (a.get("detail") or "").lower() or code.startswith("suppressed")
                                     or code in ("100560", "100581", "18027", "18320", "101156", "100589")) else "image"
            kind = (f"multipack, {pack}-pack of family {fam}" if a["multipack"] and pack else "multipack"
                    if a["multipack"] else f"single product (the 1-pack of multipack family {fam})" if fam
                    else "single product")
            sp.append(f"Problem image: the {which} ({kind}; Amazon product type {a['product_type'] or '?'}).")
            ours = pim.get(item_number(a)) or {}
            a["our_image"] = ours.get("image") or ""
            a.update(_producthub_images(item_number(a)))
            if a["main_image"]:
                sp.append(f"Main image Amazon has now: {a['main_image']}")
            if code == "20000":
                url = (re.search(r"https?://\S+", a.get("detail") or "") or [None])[0]
                sp.insert(0, _link_check(url) + " Amazon timed out because Scene7 builds the 2500 px image on "
                             "the first request.")
            elif a["multipack"]:
                sp.append(f"Fix: make a new {pack or 'multipack'}{'-pack' if pack else ''} main image in Images > "
                          "Generate (every unit shown, or the N/PACK sticker on the product)." + (" Amazon read text on "
                                      "this main image, possibly the pack sticker." if code in ("100581", "18027") else "")
                          + IMAGE_ROUTE)
            else:
                sp.append("Fix: use our product photo on white, filling about 85% of the frame (Images > Generate "
                          "can clean it up)." + IMAGE_ROUTE)
            c = cat.get(a.get("asin")) or {}
            if c or ours:
                up_o, up_a = str(ours.get("upc") or "").lstrip("0"), str(c.get("UPC") or "").lstrip("0")
                same = up_o and up_a and (up_o in up_a or up_a in up_o)
                if up_o and up_a and not same and code != "100560":
                    sp.insert(0, f"UPC check: ours {ours.get('upc')} isn't the ASIN's ({c.get('UPC')}); the "
                                 "listing may be on the wrong ASIN, so check that before fixing the image.")
                sp.append(f"Ours: UPC {ours.get('upc') or '?'}, model {ours.get('model') or '?'}. Amazon's "
                          f"{a.get('asin')}: UPC {c.get('UPC') or '?'}, model {c.get('model') or '?'}, title "
                          f"{str(c.get('title') or '?')[:90]}.")
                if code == "100560" and up_o and up_a:
                    if same:
                        a.update(why_code="100560: right ASIN, image rejected",
                                 fix="Same UPC, so the listing is on the right product: Amazon rejects the main "
                                     "image itself. Send our product photo (or a cleaned one) as the main image."
                                     + IMAGE_ROUTE,
                                 who="Images")
                    else:
                        a.update(why_code="100560: wrong ASIN for our UPC",
                                 fix=f"Our UPC {ours.get('upc')} isn't this ASIN's ({c.get('UPC')}): the listing "
                                     "is matched to a different product. Fix the ASIN match (relist on the right "
                                     "ASIN or open a catalog case); a new image won't help.", who="Listing ops")
                if ours.get("image"):
                    sp.append(f"Our photo (product master): {ours['image']}")
        elif code in ATTR_CODES:
            attr = _attr_name(a.get("detail") or "")
            sch = schemas.get(a["product_type"]) or {}
            key, vals, desc = allowed_values(sch, attr) if attr and sch else ("", [], "")
            sent = _sent_value(a.get("detail") or "")
            if sent:
                sp.append(f"We sent: '{sent}'")
            if vals:
                import difflib
                near = difflib.get_close_matches(sent, [str(v) for v in vals], n=3, cutoff=0.4) if sent else []
                if near:
                    sp.append(f"Closest allowed: {', '.join(near)}")
                shown = ", ".join(map(str, vals[:40])) + (f" ... ({len(vals)} in all)" if len(vals) > 40 else "")
                sp.append(f"Allowed values for '{attr}' ({key}) on product type {a['product_type']}: {shown}")
            elif key:
                mx = _max_len((sch.get("properties") or {}).get(key) or {})
                sp.append(f"'{attr}' ({key}) on {a['product_type']} is free text" + (f", at most {mx} characters"
                          if mx else "") + f": {desc[:200]}")
            elif attr:
                stems = {w[:4] for w in re.findall(r"[a-z]{4,}", attr.lower())}
                near = [k for k, v in (sch.get("properties") or {}).items()
                        if stems & {w[:4] for w in re.findall(r"[a-z]{4,}", (k + " " + str(v.get("title", ""))).lower())}]
                sp.append(f"Attribute: '{attr}' isn't in Amazon's current definition of {a['product_type'] or '?'}"
                          + (f"; possibly {', '.join(near[:3])}" if near else "")
                          + ". Check the flat file or Seller Central for the field with that label.")
            if "Based on the data from" in (a.get("detail") or ""):
                conds = _conditions(sch, key) if key else []
                if conds:
                    field, need = conds[0]
                    # Amazon lists the value in several languages (dot, Kropka, Punkt...): the first ASCII one is ours
                    need = [x for x in need if str(x).isascii()][:1] or need[:1]
                    a.update(why_code=f"{code}: needs {field}",
                             fix=f"Amazon accepts '{sent or attr}' for {attr} only when {field} is "
                                 f"{' or '.join(map(str, need[:5]))}. Set {field} to that (if it describes the "
                                 f"product) or change {attr}; then resubmit.", who="Listing ops")
                    sp.append(f"Rule in Amazon's definition: {key} takes these values only when {field} is "
                              f"{', '.join(map(str, need[:5]))}.")
                else:
                    sp.append("This is a dependency rule: the value is allowed in general, but not together with "
                              "the other attribute named in the message. Change one of the two.")
            if attr and not a.get("why_code") and CODE_ACTIONS.get(code) == _ATTR:
                # one group per attribute, so each row of Actions is one fix
                if code == "99022":
                    fx = f"'{attr}' is missing its unit. Add one of Amazon's allowed units and resubmit."
                elif attr.lower() == "variation theme":
                    fx = ("Amazon doesn't accept the variation theme we sent for this product type. Use one of the "
                          "themes Amazon allows for it (the family's other children show which one) and resubmit "
                          "the family.")
                else:
                    fx = f"Amazon doesn't accept the value we sent for '{attr}'. Send one of its allowed values and resubmit."
                a.update(why_code=f"{code}: {attr}", fix=fx, who="Listing ops")
        elif code == "100238":
            a.update(_producthub_images(item_number(a)))
        elif code == "100390":
            kind = _doc_kind(a.get("detail") or "")
            a.update(why_code=f"100390: {kind} documents", fix=CODE_ACTIONS["100390"][0], who="Brand & legal")
        elif code == "100339":
            fld = (re.search(r"from attribute (.+?) to ensure", a.get("detail") or "") or [None, ""])[1]
            if fld:
                a.update(why_code=f"100339: {fld}", who="Copy",
                         fix=f"Send the {fld} as plain text, without HTML, and resubmit.")
            if "descr" in fld.lower():
                try:
                    import requests
                    d = requests.get(f"https://producthub.internal.example/merc/app/api/products/{item_number(a)}",
                                     timeout=15).json()
                    txt = ((d.get("attributes") or {}).get("extndDscr")
                           or (d.get("attributes") or {}).get("shortDscr") or "")
                    plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", txt)).strip()
                    if plain:
                        sp.append(f"Plain text to send: {plain[:600]}" + ("..." if len(plain) > 600 else ""))
                        sp.append("ProductHub's description has no HTML, so it's added after ProductHub, in the feed."
                                  if plain == txt.strip() else "ProductHub's description has HTML: remove it there.")
                except Exception:
                    pass
            else:
                sp.append(f"ProductHub doesn't hold a '{fld}' field: the code is in the value the feed sent for it. "
                          "Clear that field (or send it as plain text) and resubmit.")
        elif code in ("13043", "18701", "18555") or a["kind"] == "no_price":
            if code in ("18555", "18701") and not r.get("threshold"):
                a.update(why_code=code, who="Pricing", fix=(
                    "Amazon thinks the price is too high but didn't say what it expects. Set the price in ProductHub "
                    "from the benchmark below."))
            if r.get("exc"):
                sp.append(f"Repricer: {r['exc']}: {(r.get('exc_msg') or '')[:160]}")
                if "DELIVERY_COST_MISSING" in (r.get("exc") or ""):
                    a.update(why_code="13043: no delivery cost in cost to serve",
                             fix="The repricer can't price it: cost to serve has no delivery cost for this "
                                 "fulfillment mode. The price benchmark gives an estimated range meanwhile.",
                             who="Pricing")
            elif r.get("decision") == "DO_NOT_PUBLISH" and code == "13043":
                a.update(why_code="13043: repricer didn't send its price",
                         fix=f"The repricer has a price ({_money(r.get('final'))}) but didn't send it "
                             f"({r.get('reason')}). Ask the repricer's "
                             "owners to republish; it thinks the price is unchanged while Amazon has $0.00.",
                         who="Pricing")
            pass
        if team(a) == "pricing" and not is_temp(a) and a["kind"] != "buyable_again":
            sp = [x for x in sp if not x.startswith("Our offer: ")] + _price_lines(r, li, cost.get(item_number(a)))
        if code in CATALOG_CODES and cat.get(a.get("asin")):
            c = cat[a["asin"]]
            shown = "; ".join(f"{k} {str(v)[:80]}" for k, v in c.items() if v not in (None, "", "None"))
            if code in ("5995", "18299", "18304", "100898"):
                theirs, ours = str(c.get("brand") or ""), str(a.get("brand") or "")
                note = ""
                if theirs and ours and theirs != ours and theirs.lower() == ours.lower():
                    note = f" They differ only in capitals: send '{theirs}' exactly."
                elif theirs and ours and theirs.lower() != ours.lower():
                    note = (f" Different names: sending '{theirs}' (the page's) should clear this, if it's the "
                            "same brand.")
                sp.insert(0, f"Brand on Amazon's detail page: {theirs or '?'}; ours (product master): "
                             f"{ours or '?'}.{note}")
            bits = [str(c.get("title") or "")[:120]]
            if c.get("brand"):
                bits.append(f"brand {c['brand']}")
            n = c.get("number of items") or c.get("unit count")
            if n not in (None, "", "None"):
                bits.append(f"{n} items")
            if code in ("100898", "100899", "100893", "101248") and c.get("variation theme"):
                bits.append(f"varies by {str(c['variation theme']).lower().replace('_', ' ')}")
            sp.append("Amazon's page now: " + " · ".join(b for b in bits if b))
        if fix_area(a) == "price":
            # what's visible on Amazon anyway, for the benchmark's 'Listings with a price alert' tab.
            # Never floors, ranges or costs: this sheet goes to listing ops (the content lead's team).
            a["price_facts"] = {k: v for k, v in {
                "our": r.get("our_landed") or r.get("price") or li.get("price"), "bb": r.get("bb"),
                "bb_by": ("amazon" if _yes(r.get("bb_amazon")) else "us" if _yes(r.get("we_win"))
                          else "other" if r.get("bb") else ""),
                "threshold": r.get("threshold"), "mode": r.get("mode")}.items() if v not in (None, "")}
            code_, fix_, who_ = action(a)
            if "ProductHub" not in fix_:
                fix_ += PRODUCTHUB_NOTE
            a.update(why_code=code_, fix=fix_, who=who_ or "Pricing")
        if is_temp(a) and code == "13043":
            a.update(why_code="13043: temporary offer, no price", who="",
                     fix="Nothing to price: the temporary offer has no price on purpose. Close it once the image is fixed.")
        a["specifics"] = sp
    return res


def producthub_listing_fails(timeout: float = 60) -> list[dict]:
    """Every Amazon row on ProductHub's Listing Fail tab (states SUBMISSION_FAILED and PIPELINE_ERROR)."""
    import requests
    rows, page = [], 0
    while True:
        r = requests.get(PRODUCTHUB_PIPELINE, timeout=timeout, params={
            "page": page, "size": 100, "states[]": ["SUBMISSION_FAILED", "PIPELINE_ERROR"],
            "marketplaces[]": "AMAZON", "excludeAlreadyListed": "true"})
        r.raise_for_status()
        d = r.json()
        rows += d.get("content") or []
        if d.get("last", True) or not d.get("content") or page > 50:
            return rows
        page += 1


def add_listing_fails(res: dict, rows: list[dict] | None = None) -> dict:
    """Put ProductHub's listing failures into `res` as kind 'listing_failed' alerts (replacing any from an
    earlier pass), and the already-listed ones as a count per account in res['listing_fail']. Keeps
    only what we need: no reviewer notes (they carry people's emails)."""
    try:
        rows = producthub_listing_fails() if rows is None else rows
    except Exception as e:  # off the VPN: keep the Snowflake alerts, say why these are missing
        res["listing_fail"] = {"error": f"{e.__class__.__name__}: {str(e)[:150]}",
                               "pulled": datetime.datetime.now().isoformat(timespec="seconds")}
        return res
    alerts = [a for a in res.get("alerts") or [] if a.get("kind") != "listing_failed"]
    already: dict[str, int] = defaultdict(int)
    today = datetime.date.today()
    pr, label = KINDS["listing_failed"]
    new = []
    for x in rows:
        ctx = x.get("context") or {}
        p = ctx.get("northwindProduct") or {}
        since = (x.get("lastModifiedOn") or "")[:10]
        items = ctx.get("listingItems") or [{}]
        for li in items:
            err = li.get("error") or {}
            code = err.get("code") or ""
            acct = (li.get("storefront") or "?").lower()
            if code == "ASIN_ALREADY_LISTED":
                already[acct] += 1
                continue
            short, fix = FAIL_ACTIONS.get(code, (code.replace("_", " ").lower(), DEFAULT_ACTION[0]))
            sp = []
            if since:
                days = (today - datetime.date.fromisoformat(since)).days
                sp.append(f"Failed on {since} ({days} day{'s' if days != 1 else ''} ago), as ProductHub shows it.")
            new.append({
                "kind": "listing_failed", "label": label, "priority": pr, "sku": x.get("northwindSku") or "",
                "asin": li.get("resolvedIdentifier") or "", "product": p.get("skuName") or x.get("description") or "",
                "detail": err.get("description") or ctx.get("errorMessage") or "Listing failed in ProductHub.",
                "own_brand": p.get("isOwnBrand") == "Y", "brand": p.get("brandName") or "",
                "item": x.get("northwindSku") or "", "accounts": [acct], "since": since,
                "why_code": short, "fix": fix.format(acct=acct.upper()), "who": "Listing ops",
                "specifics": sp})
    new.sort(key=lambda a: (not a["own_brand"], a["why_code"], a["sku"]))
    res["alerts"] = alerts + new
    for k in ("counts", "own_counts"):
        res.setdefault(k, {})
        res[k].pop("listing_failed", None)
    if new:
        res["counts"]["listing_failed"] = len(new)
        own = sum(a["own_brand"] for a in new)
        if own:
            res["own_counts"]["listing_failed"] = own
    res["listing_fail"] = {"pulled": datetime.datetime.now().isoformat(timespec="seconds"),
                           "rows": len(rows), "alerts": len(new), "already_listed": dict(already)}
    return res


def listing_fail_note(res: dict) -> str:
    """One line on what the Listing failed alerts leave out (or why they're missing)."""
    lf = res.get("listing_fail") or {}
    if lf.get("error"):
        return "ProductHub's Listing Fail tab couldn't be read (needs the VPN), so failed listings aren't shown."
    al = lf.get("already_listed") or {}
    if not al:
        return ""
    n = sum(al.values())
    by = ", ".join(f"{k.upper()} {v}" for k, v in sorted(al.items(), key=lambda kv: -kv[1]))
    return (f"{n} more on ProductHub's Listing Fail tab failed only because the ASIN is already live on another "
            f"of our accounts ({by}). Nothing to do unless it should move account.")


# ProductHub's "Live listing issues" tab (2026-11-30): Amazon's listing record per offer ProductHub created,
# re-checked by ProductHub ("system:reconciliation"), unevenly: 5,124 of 9,981 last checked 2026-08-02.
# Snowflake covers the rest better (15,847 listings with an error, fresher), so only one thing is taken
# from here: offers with no ASIN. Amazon's listing report never includes those, so we can't see them.
PRODUCTHUB_LIVE = "https://producthub.internal.example/merc/app/api/v1/listing-lifecycle/live-issues"
# Most telling code first; 13043 (price 0.00) comes with nearly all of them and is a side effect.
NO_ASIN = {  # code -> (short reason, what to do)
    "56610": ("brand blocked by Amazon", "Amazon has blocked every listing for this brand. It can't be listed: "
              "block the SKU in ProductHub."),
    "5886": ("restricted generic ASIN", "The ASIN it matched is a restricted generic ASIN we've never sold on, "
             "so Amazon won't attach our offer. Create our own ASIN with the real brand and UPC, or drop it."),
    "5885": ("restricted generic ASIN", "The ASIN it matched is a restricted generic ASIN we've never sold on, "
             "so Amazon won't attach our offer. Create our own ASIN with the real brand and UPC, or drop it."),
    "8056": ("wrong ASIN sent", "ProductHub sent the wrong ASIN as the product ID. Resubmit with the right ASIN, "
             "or with the UPC instead."),
    "8567": ("data too thin for a new ASIN", "No ASIN matches and the data to create one is invalid (Amazon "
             "names the field). Correct it in ProductHub and resubmit."),
    "8560": ("data too thin to match an ASIN", "Not enough data to match or create an ASIN. Check the UPC "
             "(12 digits) or EAN (13), fill the required fields in ProductHub, and resubmit."),
    "8541": ("our data contradicts the catalog", "Our data contradicts the Amazon product our UPC matched "
             "(Amazon names the attribute). Check the UPC; correct the attribute in ProductHub if ours is wrong, "
             "else open a catalog case. Then resubmit."),
    "8058": ("required field missing", "A field Amazon needs is missing (named in the message). Fill it in "
             "ProductHub and resubmit."),
    "90220": ("required field missing", "A field Amazon needs is missing (named in the message). Fill it in "
              "ProductHub and resubmit."),
    "13013": ("not in Amazon's catalog", "Amazon has no product to attach this offer to. If the product isn't "
              "on Amazon yet, it needs a new ASIN: send the full product data (UPC, brand, title, images) "
              "from ProductHub and resubmit."),
}
_NO_ASIN_RANK = list(NO_ASIN)


def producthub_live_issues(timeout: float = 300) -> list[dict]:
    """ProductHub's Live listing issues, trimmed to what we use (no attributes, no people)."""
    import requests
    out, page = [], 0
    while page < 100:
        d = requests.get(PRODUCTHUB_LIVE, timeout=timeout, params={
            "states": ["INACTIVE", "LISTING_FAILED"], "page": page, "size": 500}).json()
        for y in d.get("content") or []:
            sn = y.get("attributeSnapshot") or {}
            su = (sn.get("summaries") or [{}])[0]
            out.append({"sku": y.get("sellerSku") or "", "acct": (y.get("storefrontCode") or "").lower(),
                        "checked": (y.get("mdfdTms") or "")[:10], "created": (y.get("crtdTms") or "")[:10],
                        "asin": su.get("asin") or "", "name": su.get("itemName") or "",
                        "issues": [(i.get("code") or "", i.get("message") or "") for i in sn.get("issues") or []
                                   if i.get("severity") == "ERROR"]})
        if d.get("last", True) or not d.get("content"):
            break
        page += 1
    return out


def _snowflake_asins(skus: list[str]) -> dict:
    """sku -> ASIN on the latest listing load, for offers ProductHub still shows without one."""
    from pipeline.providers import sqp_snowflake
    cur = sqp_snowflake.connect().cursor()
    cur.execute(f"""select sku, max(asin) from {L} where report_date = (select max(report_date) from {L})
        and sku in {_IN} group by 1""", (json.dumps(skus),))
    return {r[0]: r[1] or "" for r in cur.fetchall()}


def add_no_asin(res: dict, rows: list[dict] | None = None, known: dict | None = None) -> dict:
    """Offers ProductHub created that never attached to an ASIN, as kind 'no_asin' alerts. `known` is
    sku -> ASIN from today's Snowflake load: an offer that has an ASIN there now is attached, ProductHub just
    hasn't re-checked it. Without `known` it's looked up (skipped if Snowflake can't be reached)."""
    try:
        rows = producthub_live_issues() if rows is None else rows
    except Exception as e:
        res["no_asin"] = {"error": f"{e.__class__.__name__}: {str(e)[:150]}"}
        return res
    cand = [r for r in rows if not r["asin"] and r["issues"]]
    if known is None:
        try:
            known = _snowflake_asins(sorted({r["sku"] for r in cand}))
        except Exception:
            known = {}
    alerted = {a["sku"] for a in res.get("alerts") or [] if a.get("kind") != "no_asin"}
    alerts = [a for a in res.get("alerts") or [] if a.get("kind") != "no_asin"]
    pr, label = KINDS["no_asin"]
    new, seen = [], set()
    for r in cand:
        if known.get(r["sku"]) or r["sku"] in alerted or (r["sku"], r["acct"]) in seen:
            continue
        seen.add((r["sku"], r["acct"]))
        codes = [c for c, _ in r["issues"]]
        main = next((c for c in _NO_ASIN_RANK if c in codes), None)
        if main:
            short, fix = NO_ASIN[main]
        else:   # e.g. only image or price errors: the code's usual action
            main = codes[0]
            short = SHORT.get(main, f"Amazon error {main}")
            fix = CODE_ACTIONS.get(main, DEFAULT_ACTION)[0]
        msg = next(m for c, m in r["issues"] if c == main)
        others = sorted(set(codes) - {main})
        sp = []
        if r["created"]:
            sp.append(f"Created in ProductHub on {r['created']}; ProductHub last checked it against Amazon on {r['checked']}"
                      + (f" ({_ago(r['checked'])})." if r["checked"] else "."))
        if others:
            sp.append("Amazon also reported: " + ", ".join(
                f"{c} ({SHORT.get(c) or NO_ASIN.get(c, ('',))[0] or 'see Seller Central'})" for c in others)
                + (". The 0.00 price (13043) is a side effect of having no ASIN." if "13043" in others else "."))
        new.append({"kind": "no_asin", "label": label, "priority": pr, "sku": r["sku"], "asin": "",
                    "product": r["name"], "detail": f"{main}: {_amazon_says(msg)[:600]}", "own_brand": False,
                    "brand": "", "item": (re.match(r"\d{6,9}", r["sku"]) or [""])[0], "accounts": [r["acct"]],
                    "why_code": f"no ASIN: {short}", "fix": fix, "who": "Listing ops", "specifics": sp,
                    "since": r["created"]})
    _brand_fill(new)
    new.sort(key=lambda a: (not a["own_brand"], a["why_code"], a["sku"]))
    res["alerts"] = alerts + new
    for k in ("counts", "own_counts"):
        res.setdefault(k, {}).pop("no_asin", None)
    if new:
        res["counts"]["no_asin"] = len(new)
        own = sum(a["own_brand"] for a in new)
        if own:
            res["own_counts"]["no_asin"] = own
    res["no_asin"] = {"pulled": datetime.datetime.now().isoformat(timespec="seconds"), "producthub_rows": len(rows),
                      "without_asin": len(cand), "attached_since": sum(1 for r in cand if known.get(r["sku"])),
                      "alerts": len(new)}
    return res


def _ago(day: str) -> str:
    """'today', '1 day ago', '120 days ago' (ProductHub's times are UTC, so tonight can read as tomorrow)."""
    n = max(0, (datetime.date.today() - datetime.date.fromisoformat(day)).days)
    return "today" if n == 0 else f"{n} day{'s' if n != 1 else ''} ago"


def _brand_fill(alerts: list[dict]) -> None:
    """Brand and own brand from the product master, by item number (ProductHub's live record has neither)."""
    items = sorted({a["item"] for a in alerts if a["item"]})
    if not items:
        return
    try:
        from pipeline.providers import sqp_snowflake
        cur = sqp_snowflake.connect().cursor()
        cur.execute(f"""select to_varchar(sku_num), any_value(brand_nm), max(own_brand_ind)
            from {PIM} where to_varchar(sku_num) in {_IN} group by 1""", (json.dumps(items),))
        pm = {r[0]: r for r in cur.fetchall()}
    except Exception:
        return
    for a in alerts:
        r = pm.get(a["item"])
        if r:
            a["brand"] = r[1] or ""
            a["own_brand"] = str(r[2] or "").upper() in ("Y", "1", "TRUE")


def run(on: str | None = None, to: str | None = None) -> tuple[Path, dict]:
    p = pull(on)
    res = diff(p)
    try:
        enrich(res)
    except Exception as e:  # the alerts still go out with generic actions
        print("enrich failed:", e.__class__.__name__, str(e)[:200])
    add_listing_fails(res)
    today = p["dates"][-1]
    add_no_asin(res, known={sku: (h.get(today) or {}).get("asin") or "" for sku, h in p["hist"].items() if today in h})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    js = OUT_DIR / f"listing_alerts_{res['today'].replace('-', '')}.json"
    js.write_text(json.dumps(res, indent=1, default=str))
    xlsx = write_xlsx(res, js.with_suffix(".xlsx"), only="content")   # the content lead's content team
    write_xlsx(res, js.with_name(js.stem + "_pricing.xlsx"), only="price")   # the pricing team
    to = to or os.environ.get("LISTING_ALERTS_EMAIL")
    if to:
        ok, why = email(res, to, xlsx)
        print("email:", why)
    return js, res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="compare this day's load with the one before")
    ap.add_argument("--email", help="also email the summary and sheet here")
    ap.add_argument("--pricing-file", metavar="JSON", help="rewrite the content and pricing workbooks from a saved run")
    ap.add_argument("--listing-fails", metavar="JSON", help="add ProductHub's Listing Fail rows to a saved run")
    a = ap.parse_args(argv)
    if a.listing_fails:
        js = Path(a.listing_fails)
        res = add_no_asin(add_listing_fails(json.loads(js.read_text())))
        print(res.get("no_asin"))
        js.write_text(json.dumps(res, indent=1, default=str))
        print(res["listing_fail"], listing_fail_note(res), sep="\n")
        return
    if a.pricing_file:
        js = Path(a.pricing_file)
        res = json.loads(js.read_text())
        print(write_xlsx(res, js.with_suffix(".xlsx"), only="content"))
        print(write_xlsx(res, js.with_name(js.stem + "_pricing.xlsx"), only="price"))
        return
    path, res = run(a.date, a.email)
    print("\n".join(summary_lines(res)))
    print(path)


if __name__ == "__main__":
    main()
