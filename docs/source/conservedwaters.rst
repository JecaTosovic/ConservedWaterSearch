.. _conservedwaters_theory_background_methods:

Theory, Background, and Methods
===============================

Understanding Conserved Water Molecules
---------------------------------------

Conserved water refers to water molecules that maintain specific, stable positions and orientations within biological systems, such as the active sites of proteins. These waters play pivotal roles in biochemical processes like protein-ligand binding and enzymatic reactions. Their presence and orientations significantly influence both the thermodynamics and kinetics of these processes. The importance of these water networks in influencing the thermodynamic signature of ligand-protein binding has been the subject of several studies. For example, researchers studied how water networks affect the thermodynamics of binding between phosphonopeptide inhibitors and the enzyme thermolysin. They found a direct correlation between the structure of the water networks and the thermodynamic profiles of the binding interactions :cite:`Betz2016,ENGLERT2010,Biela2012,Biela2013,Krimmer2014,Krimmer2016,Cramer2017`. In another study, mutations that disrupted nearby water networks were found to lower the affinity of ligand-protein binding in the *Haemophilus influenzae virulence* protein SiaP :cite:`Darby2019`. These findings highlight that the stabilization of water molecules through water network formation leads to more favorable binding signatures, emphasizing the critical role that conserved water plays in biochemical interactions.



Overview of the Methodology
---------------------------

The developed method focuses on the identification and classification of conserved water molecules and their networks derived from molecular dynamics (MD) simulations :cite:`conservedwatersearch2022`. A distinguishing aspect of this approach is its two-fold analytical capability: it not only pinpoints the positions of oxygen atoms but also performs a novel analysis of hydrogen orientations. Additionally, the method incorporates a residence time criterion. It ensures that the water molecules in selected clusters are present in their respective positions for the majority of the simulation time, thus qualifying them as conserved water molecules. Working in conjunction with the hydrogen orientation analysis, this residence time criterion provides a robust classification of water molecules into three distinct types: Fully Conserved Water (FCW), Half Conserved Water (HCW), and Weakly Conserved Water (WCW), based on their preferred hydrogen orientations toward the receptor. This classification is a significant advancement over existing methods and provides critical insights into the roles and contributions of individual waters in the network. As a result, it offers a more comprehensive understanding of the water network's stability. The method is particularly useful in protein-ligand systems to understand water networks and their effects on binding thermodynamics, but it is general enough to be applicable to water networks at any type of surface. The method relies exclusively on data from MD simulations, eliminating the need for any crystal water data.





Types of Conserved Waters in Our Approach
-----------------------------------------

Conserved waters are categorized into three main types based on hydrogen atom orientations:

- **Fully Conserved Water (FCW)**: Both hydrogen atoms exhibit a unique preferred orientation.

- **Half Conserved Water (HCW)**: One hydrogen atom has a unique preferred orientation, while the other hydrogen atom can have multiple orientations. HCWs are further divided into two subtypes:

  - **HCW-I**: One hydrogen is strongly oriented toward one acceptor, while the other switches between two different acceptors.
  - **HCW-II**: One hydrogen maintains a strong orientation toward a single acceptor, while the other moves in a circle, maintaining an optimal water angle. An HCW whose second hydrogen moves freely around the first is reported as one water with the second hydrogen equal to the first, which means it has no preferred direction; it is not a water geometry. In some sites this depends on the order of the molecules: of 24 sites of 60 to 200 molecules with the second hydrogen at random azimuths, each in 60 orders, 1426 of the 1440 results are this water and the other 14, on two sites, a WCW or no water. When the second hydrogen has one or more clear preferred directions on its circle among orientations spread around it, only those are reported, each as an ordinary water, as long as the clustering finds such a direction apart from the spread orientations: a direction held by 40% of the molecules is found on 8 of 8 sites with 500 molecules, on 6 with 1000, on 1 with 1500 and on none with 2000 or more (one water with the second hydrogen equal to the first instead); held by 60%, on 8 of 8 up to 1000 molecules, 7 with 1500, 6 with 2000 and none with 3000. When the second hydrogen has only separate tight states and nothing spread between them (fewer than 15% of its orientations outside the states), each state the clustering finds with 5 or more molecules is reported, each as an ordinary water; small states are often missed. On sites of tight states (azimuth scatter 3° to 6°) at least 40° apart with nothing spread between them, a state is found on 30% of sites when it holds 5 or 6 molecules, 66% with 7 to 14, 81% with 15 to 29 and 91% with 30 or more; on 25% when it holds under 15% of the molecules of the site and on 83% with 15% or more. With azimuth scatter 15° these are 5%, 15%, 39% and 71%, and 4% and 50%. Eight equal states (12.5% of the molecules each) of 150 molecules are rarely all reported: all eight on 6 of 48 sites, one water with the second hydrogen equal to the first on 28. Several separate tight states that the clustering leaves out together can be reported as one water at their mean, 20° or more from every state: five states 72° apart holding 33, 67, 100, 133 and 167 of 500 molecules give such a water on 6 of 6 sites. A wide state (scattered 18° to 30°) 120° from two tight states is missed on 15 of 48 sites of 80 molecules and on at most 1 of 48 from 150 molecules; 70° from them on 31, 14, 11, 4 and none of 48 sites of 80, 150, 300, 500 and 1000 molecules.

- **Weakly Conserved Water (WCW)**: Hydrogen atoms can have several sets of preferred orientations without a single dominant one. WCWs can have different configurations, such as doublets (WCW-I), triplet (WCW-II), or a circular orientation (WCW-III).

Each preferred orientation is reported as one water. A single peak comes out as one water at the mean of the whole peak up to about 20° wide (rms angle of the orientations to their mean): one water on 95% of sites of 20 to 1000 molecules at 20°, on 74% at 25° (no water on 19%) and on 28% at 30° (no water on 65%). Two peaks with a dip between them come out as two waters, each at its own mean, as far as the number of molecules shows the dip: two equal peaks of 30 molecules each are told apart in about two thirds of cases at 4.5 standard deviations apart, of 100 at 3.5 to 4 and of 300 at 3 to 3.5, and a peak of fewer than about 10 molecules shows no dip at any distance. Two states of one hydrogen 30° to 60° apart in 30 molecules are therefore two waters on all sites with 15 and 15 molecules scattered 3° to 5° (rms) and on 90% scattered 8°; on 71% with 10 and 20 molecules scattered 3° to 5°, 58% scattered 8° and 43% scattered 10°; on 23% to 33% with 7 or 8 and 22 or 23 and on 6% with 5 and 25. The others are one FCW at the mean of both, more than 10° from both states on 23% of the sites with 10 and 20 molecules scattered 3° to 5°. A WCW always has at least two waters.


.. image:: https://raw.githubusercontent.com/JecaTosovic/ConservedWaterSearch/main/docs/source/figs/WaterTypes.png
  :width: 700


FCW and HCW water molecules are more likely to represent real conserved water molecules in the system compared to WCW. This is attributed to the single preferred hydrogen orientation in both FCW and HCW, which presents an additional stringent criterion (besides the cluster size of oxygen clusters) that indirectly mandates a residence time for these molecules to be very close to 100%.

On the contrary, WCW molecules possess a considerably lower likelihood of representing conserved water molecules. This discrepancy primarily originates from the lax orientation criteria associated with WCW molecules, which, in contrast to the rigid preferred hydrogen orientations in FCW and HCW, allow for multiple preferred orientations. This leniency in hydrogen orientation lacks a stringent criterion that could indirectly enforce a high residence time, a characteristic indicative of conserved water molecules.

Additionally, the fundamental condition for WCW clustering is centered around maintaining comparable cluster sizes and ensuring an acceptable water angle between clusters, as opposed to adhering to a specific hydrogen orientation. This condition, although encouraging a variety of orientations, falls short in ascertaining a high residence time, thereby not guaranteeing the conservation of water molecules within the system.

Furthermore, the flexible orientation criteria for WCW molecules make them prone to potential mobility and variability in occupying designated positions within the clusters. Such mobility may result in different water molecules sporadically assuming the designated WCW positions, consequently undermining the reliability and conservation status of these molecules within the system. This variability, coupled with the absence of a rigid hydrogen orientation criterion, diminishes the confidence level in WCW molecules representing real conserved water molecules, rendering them less reliable in this aspect compared to FCW and HCW molecules.


.. rubric:: References:
.. bibliography:: references/references.bib
