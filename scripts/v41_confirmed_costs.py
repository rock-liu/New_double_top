"""H40. Repeat the H28 and H30 diagnostics on a confirmed market ledger."""
from scripts.v41_market_capacity import load_book,inspect,costs
from scripts.v41_price_stress import main as prices


def review(name="h39",source="h27",prefix="h40"):
    book = load_book(name,source)
    costs(book,prefix)
    inspect(book,prefix)
    prices(book,prefix)


if __name__=="__main__":
    review()
