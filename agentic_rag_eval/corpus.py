"""Synthetic document corpus.

All documents are invented sample content written for this demo, in the
style of consumer financial-services help articles. They contain no real
company information and no real customer data.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import UnknownDocumentError


@dataclass(frozen=True)
class Document:
    """A single document in the corpus."""

    doc_id: str
    title: str
    text: str


DOCUMENTS: list[Document] = [
    Document(
        doc_id="savings-interest",
        title="How Savings Account Interest Works",
        text=(
            "A savings account earns interest on the balance you keep in the account. "
            "The annual percentage yield, or APY, tells you how much interest you earn in a year, including compounding. "
            "Interest is usually compounded daily or monthly, which means you earn interest on your interest as well as on your deposits. "
            "Banks can change savings rates at any time because most savings APYs are variable. "
            "Interest earned on a savings account is generally taxable as ordinary income in the year it is paid."
        ),
    ),
    Document(
        doc_id="credit-card-apr",
        title="Understanding Credit Card APR",
        text=(
            "APR stands for annual percentage rate, and on a credit card it is the yearly cost of carrying a balance. "
            "If you pay your full statement balance by the due date, most cards charge no interest on purchases because of the grace period. "
            "When you carry a balance, interest is calculated on your average daily balance and added each billing cycle. "
            "Cash advances usually have a higher APR than purchases and often have no grace period. "
            "A penalty APR can be applied when a payment is more than 60 days late."
        ),
    ),
    Document(
        doc_id="money-market-funds",
        title="What Is a Money Market Fund?",
        text=(
            "A money market fund is a type of mutual fund that invests in short-term, high-quality debt such as Treasury bills. "
            "Money market funds aim to keep a stable share price of one dollar, although that price is not guaranteed. "
            "These funds are not insured by the FDIC, unlike a bank money market deposit account. "
            "Investors use money market funds to park cash while earning a yield that usually tracks short-term interest rates. "
            "A fund's seven-day yield is the standard way to compare what different money market funds currently pay."
        ),
    ),
    Document(
        doc_id="index-funds",
        title="Index Funds Explained",
        text=(
            "An index fund is a mutual fund or ETF built to track the performance of a market index such as the S&P 500. "
            "Because index funds follow a rules-based approach instead of picking stocks, their expense ratios are usually low. "
            "An expense ratio is the annual fee charged as a percentage of the money you have invested in the fund. "
            "Index funds provide broad diversification in a single holding because they own every company in the index. "
            "Index funds do not try to beat the market, so they tend to perform in line with the index they track, minus fees."
        ),
    ),
    Document(
        doc_id="emergency-fund",
        title="Building an Emergency Fund",
        text=(
            "An emergency fund is cash set aside to cover unexpected expenses such as a job loss or a car repair. "
            "A common guideline is to save three to six months of essential living expenses. "
            "Financial planners often suggest keeping the emergency fund in a high-yield savings account where it is safe and easy to reach. "
            "Starting with a smaller goal, such as one thousand dollars, makes the habit easier to build before expanding the fund. "
            "An emergency fund should not be invested in stocks because the market can be down exactly when you need the money."
        ),
    ),
    Document(
        doc_id="credit-scores",
        title="What Affects a Credit Score?",
        text=(
            "A credit score is a number lenders use to estimate how likely you are to repay borrowed money. "
            "Payment history is the largest factor in most scoring models, so paying on time matters most. "
            "Credit utilization, the share of your available credit that you are using, is another major factor; keeping it below 30 percent is a common guideline. "
            "Hard inquiries from applying for new credit can lower a score by a few points for a short time. "
            "The length of your credit history also counts, so closing your oldest card can shorten your average account age."
        ),
    ),
    Document(
        doc_id="mortgage-types",
        title="Fixed-Rate vs Adjustable-Rate Mortgages",
        text=(
            "A fixed-rate mortgage keeps the same interest rate for the entire loan term, so the principal and interest payment never changes. "
            "An adjustable-rate mortgage, or ARM, has a rate that is fixed for an initial period and then adjusts with market rates. "
            "ARMs usually start with a lower rate than fixed-rate loans, which makes the initial payments cheaper. "
            "After the fixed period, an ARM rate can rise, so payments can increase significantly over time. "
            "Rate caps limit how much an ARM rate can change at each adjustment and over the life of the loan."
        ),
    ),
    Document(
        doc_id="retirement-plan",
        title="Employer Retirement Plans Basics",
        text=(
            "An employer retirement plan lets workers save for retirement directly from their paycheck with tax advantages. "
            "Contributions to a traditional plan are made pre-tax, which lowers taxable income today, and withdrawals in retirement are taxed. "
            "Many employers offer a matching contribution, contributing money when the employee contributes. "
            "Failing to contribute enough to get the full employer match is often described as leaving money on the table. "
            "If you leave the employer, you can usually roll the balance into an IRA or a new employer's plan without taxes."
        ),
    ),
    Document(
        doc_id="ira-basics",
        title="Traditional and Roth IRAs",
        text=(
            "An IRA is an individual retirement account that you open yourself rather than through an employer. "
            "Contributions to a traditional IRA may be tax-deductible, and the money grows tax-deferred until withdrawal. "
            "A Roth IRA is funded with money that has already been taxed, so qualified withdrawals in retirement are tax-free. "
            "Both account types have annual contribution limits set by the IRS, with extra catch-up contributions allowed after age 50. "
            "Withdrawing money from a traditional IRA before age 59 and a half usually triggers a 10 percent early-withdrawal penalty plus income tax."
        ),
    ),
    Document(
        doc_id="bonds-basics",
        title="How Bonds Work",
        text=(
            "A bond is a loan you make to a government or company in exchange for regular interest payments called coupons. "
            "At maturity, the issuer returns the bond's face value, also called its principal, to the bondholder. "
            "Bond prices move in the opposite direction of interest rates: when rates rise, existing bond prices fall. "
            "A bond's yield reflects both its coupon payments and any difference between its price and its face value. "
            "Credit ratings estimate how likely an issuer is to repay, and lower-rated bonds pay higher yields to compensate for risk."
        ),
    ),
    Document(
        doc_id="diversification",
        title="Why Diversification Matters",
        text=(
            "Diversification means spreading investments across different assets so no single holding can sink the whole portfolio. "
            "Stocks and bonds often move differently in the same market conditions, which can smooth overall returns. "
            "Diversification reduces the risk from any one company failing, but it does not eliminate market risk entirely. "
            "Rebalancing means periodically selling some of what grew and buying what lagged to return to your target mix. "
            "A diversified portfolio still loses value in a broad market decline; the goal is managing risk, not avoiding it."
        ),
    ),
    Document(
        doc_id="account-security",
        title="Protecting Your Financial Accounts",
        text=(
            "Multi-factor authentication adds a second check, such as a code from an app, on top of your password when you sign in. "
            "Financial institutions will never ask for your full password or one-time code by email or phone. "
            "A phishing message often creates urgency, claiming your account will be frozen unless you act immediately. "
            "Transaction alerts can notify you within minutes when money leaves your account, helping you spot fraud early. "
            "If you suspect fraud, freeze or lock the card from the mobile app and contact the institution using the number on the back of the card."
        ),
    ),
]


def get_document(doc_id: str) -> Document:
    """Return the document with the given id.

    Raises:
        UnknownDocumentError: if no document carries that id (a
            :class:`KeyError` subclass, so mapping-style callers keep working).
    """
    for doc in DOCUMENTS:
        if doc.doc_id == doc_id:
            return doc
    raise UnknownDocumentError(f"unknown document id: {doc_id}")


def corpus_text() -> str:
    """Return the full corpus as a single string (titles plus body text)."""
    return "\n\n".join(f"{doc.title}\n{doc.text}" for doc in DOCUMENTS)
