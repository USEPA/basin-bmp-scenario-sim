"""Supply-constrained annual nutrient loss from an individual operation."""

from dataclasses import dataclass


@dataclass
class DirectSource:
    """One nutrient on one operation, before combining co-located sources.

    Demand is empirical, in kg/yr at the realized animal occupancy. Collection
    removes material from the available supply before runoff treatment.
    """

    index: tuple[int, int, int]
    area_ha: float
    produced_kg: float
    demand_kg: float
    collection: float
    remaining: float = 1.

    @property
    def supply_kg(self) -> float:
        """Compute the current uncollected mass.

        Returns
        -------
        float
            Nutrient available for direct export in kg/yr.
        """
        return self.produced_kg * (1. - self.collection)

    @property
    def untreated_kg(self) -> float:
        """Limit the untreated direct loss to the uncollected supply.

        Returns
        -------
        float
            Annual nutrient loss before any runoff treatment in kg/yr.
        """
        return min(self.demand_kg, self.supply_kg)

    @property
    def runoff_kg(self) -> float:
        """Apply installed practices once to the currently available loss.

        Returns
        -------
        float
            Direct runoff in kg/yr. Even a negative BMP efficiency cannot
            mobilize more than the operation's uncollected mass.
        """
        return min(self.supply_kg, self.untreated_kg * self.remaining)

    @property
    def rate(self) -> float:
        """Normalize the direct runoff over the host parcel.

        Returns
        -------
        float
            Parcel load rate in kg/ha/yr.
        """
        return self.runoff_kg / self.area_ha

    def treat(self, multiplier: float) -> None:
        """Apply one BMP to the remaining load, observing the supply ceiling.

        Parameters
        ----------
        multiplier : float
            Fraction remaining after the realized treatment. Values above
            one represent increased mobilization. Limit this increase now
            so a later BMP acts on the actual mass.
        """
        self.remaining *= multiplier
        self._limit_mobilization()

    def recover(self, collection: float) -> float:
        """Recompute direct loss after changing the collection fraction.

        Parameters
        ----------
        collection : float
            New cumulative collection fraction of production.

        Returns
        -------
        float
            Additional direct runoff avoided in kg/yr with the same
            installed runoff treatments.
        """
        previous = self.runoff_kg
        self.collection = collection
        self._limit_mobilization()
        return previous - self.runoff_kg

    def _limit_mobilization(self) -> None:
        """Forget any demand above the supply ceiling before the next BMP."""
        if self.remaining > 1. and self.untreated_kg > 0:
            self.remaining = min(self.remaining, self.supply_kg / self.untreated_kg)
