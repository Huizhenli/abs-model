"""absmodel: Monte Carlo ABS waterfall model."""
from .assets import Asset, AssetKind, Car, PrimaryHome, VacationHome
from .cashflows import PoolCashflows, simulate_pool, pool_horizon
from .data import default_deal, generate_loan_tape
from .liabilities import PaydownMode, StructuredSecurities, Tranche, TrancheKind
from .loans import (AutoLoan, FixedMortgage, Loan, LoanKind, LoanPool, VariableMortgage,
                    level_payment)
from .metrics import DIRR_TABLE, irr_monthly, rating_from_dirr, tranche_metrics
from .scenarios import ScenarioConfig, calibrate_vasicek, generate_scenarios
from .simulation import SimulationResult, run_simulation
from .timing import Timer
from .waterfall import WaterfallResult, run_waterfall

__version__ = "0.1.0"
__all__ = [n for n in dir() if not n.startswith("_")]
