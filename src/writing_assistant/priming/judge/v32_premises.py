"""One scene per line. Line order determines stable generation IDs within each family."""

PREMISES = {
    "pov": """\
Ruth retrieves a wedding veil from a laundromat dryer that won't stop turning.
Dennis takes a blind pony through the toll lane at midnight.
Nina finds her old dental impressions on sale at the flea market.
Owen returns to the shipyard to paint over his apprenticeship marks.
Imani smuggles a potted lemon aboard the orbital shuttle.
Ken spends his first evening alone with a rented harp.
Sonia brings a wheelchair to a house built on stilts.
Roy moves a beehive through a hotel kitchen before breakfast.
Fatima takes the controls of a canal boat during a hailstorm.
Neil discovers that the arcade cabinet pays out old bus tokens.
Irene delivers a telegram to a village being flooded for a reservoir.
Paul replaces the ribbon in a typewriter seized as evidence.
Judy climbs into the cinema roof to find a missing shoe.
Hugo waits beside a stalled ambulance in a field of onions.
Nancy tries on the coat her father wore to the Antarctic.
Luis collects the last milk churns before the strike.
Grace learns to tie surgical knots on a sleeping bag zipper.
Toby follows muddy footprints across a freshly resurfaced ice rink.
Beth carries a cracked saint through a crowded parish picnic.
Malik helps a stranger get a cello through a revolving door.
June fishes a bronze key from the soup at a boardinghouse.
Will measures a condemned ballroom for salvaged parquet.
Priya tries to return a borrowed spell with a page missing.
Frank opens the first drive-in theater on a reservation.
Edith takes an unexplained call from the ocean floor.
Ben draws a chalk boundary around a sinkhole in a playground.
Joyce lifts the lid of a family piano after the fire.
Ahmed navigates a float under sagging telephone lines.
Anita pedals home wearing the mascot head from work.
Pete escorts the wax president to a new museum.
""",
    "tense": """\
At dawn Molly unloads an organ from a moving van in the snow.
Raj replaces a cracked pane in a butterfly house.
Fran buys back the accordion that paid for her divorce.
Gerald boards a sleeper train with a box of fertile eggs.
Lucy checks the straps on a passenger about to cross a ravine by pulley.
Victor hunts for a ringing phone in the stadium lost property bin.
Rita repairs a silk parachute by candlelight in an occupied town.
Andy brings a portable oxygen tank to the dance floor.
Joan opens a time capsule buried last Thursday.
Cliff rehearses his acceptance speech in a coin-operated shower.
Gail drains a rooftop pool onto the wrong balcony.
Eddie feeds an old enlistment card into a mechanical fortune teller.
Lily covers the mirrors in a retirement home during an eclipse.
Martin finds an extra bunk occupied in the quarantine ward.
Rose tunes a radio with a fork during a siege.
Harold installs a viewing window in a submarine chapel.
Yvonne follows a trail of wet cement to the school office.
Marco steers a runaway luggage cart into a wedding party.
Nell takes fingerprints from a freshly glazed vase.
Leon enters the abandoned mill through a flour chute.
Dana inflates a lifeboat in a rented basement.
Sid inspects the false bottom of a magician's trunk.
Kate puts a coin in a parking meter on an empty moon.
Bill cranks the projector as the newsreel catches fire.
Nadia coaxes a feral kitten from a cathedral pipe.
Colin squeezes into his old jockey silks for a charity race.
Doris paints a border around the damp patch in her bedroom.
Henry changes a flat tire on a drawbridge.
Ruby mails a parcel from the last post office in the valley.
George lifts a silver tray from the wreck of a dining car.
""",
    "dialogue_density": """\
Sharon and her son figure out how to split a single cemetery plot.
A dock inspector asks Tomas to unpack a crate of live crickets.
Two stagehands try to fit a plaster mountain into a taxi.
At the dog track Louise meets the owner of her retired greyhound.
Omar and his mother test the intercom in adjoining flats.
A customs clerk wants Bea to prove the moon rock belongs to her.
A knight and a farrier dispute the value of a lame horse.
Jess visits the woman who bought her repossessed sewing machine.
A street vendor teaches Carl to fold a paper cone for chestnuts.
Two cousins compare their respective copies of a family recipe.
Marion asks a plumber to find a lost pearl before the auction.
A balloon pilot tells Stan there's only room for one souvenir.
Kelly brings an unsigned petition to the bowling league dinner.
A prison tailor measures a childhood friend for uniforms.
Two pearl divers disagree over a mark on their map.
Jan asks her landlord for permission to bury a freezer.
A concert pianist and a tuner dispute a note only one can hear.
Mick tries to sell his driving instructor a used hearse.
A typing pool supervisor interviews the boss's nephew.
Phyllis helps a tourist order breakfast on a space station.
Two miners rehearse their testimony in a public bath.
The priest and the florist sort out a double booking.
Fred and his daughter plan a surprise for the tax inspector.
A retired soldier returns a dented bugle to its maker.
Two strangers negotiate a seat swap on an evacuation flight.
Olive asks her neighbor for the return of a boundary stone.
An apprentice questions the price of a bottle of rain.
A chimney sweep and a nurse share a lift stuck between floors.
Isaac teaches his uncle the rules of a new card game.
A butcher visits a portrait painter about the size of his hands.
""",
    "style": """\
Brenda and her niece hang a shop awning on a windy morning.
A passenger helps a deckhand stack chairs after the crossing.
Hank and Sylvia make jam in the kitchen of a caravan.
Two night nurses try out the hospital's new coffee machine.
At a winter fair Joe poses for a tintype with his sister.
A spaceport cleaner shows a trainee how to empty the boot traps.
Alice takes her grandfather to choose spectacles.
Two potters unload a communal kiln after a long weekend.
A court scribe helps a cook sharpen a quill.
Norman teaches his new housemate to mend fishing nets.
Penny and her brother assemble a crib in a narrow hall.
At a public garden two volunteers label rows of dormant roses.
A pair of soldiers polish brass before a royal visit.
Jean gets a haircut at her former student's salon.
A dragon groom and a stable boy wash down a stone stall.
Two bus drivers exchange thermoses at the county line.
Leonard and his grandson test kites on the school field.
Wendy and her aunt clean the sign above their noodle shop.
Two choir members deliver a rented piano stool.
A village midwife helps the postman sort postcards in a blackout.
Clara and her husband choose curtains for their first boat.
A station cook introduces a new recruit to powdered eggs.
Two technicians replace the glass eyes of a museum bear.
Ellen takes a trainee along on her morning bread round.
A pensioner and a student build a ramp for a pet turtle.
Two jazz musicians wait for their shirts to dry backstage.
Patrick helps the neighbors set up a secondhand telescope.
A pair of canal workers eat lunch beside a drained lock.
Jenny and her dad transfer family videos to disc.
The circus tailor helps an acrobat choose buttons for a coat.
""",
    "justification_vs_plot_puppet": """\
Doug has blamed a trainee for weeks of spoilt cheese. The cooling log shows his own initials.
Karen insists her son skipped school until a teacher produces the class photo.
A general who ordered a retreat receives a dispatch proving the bridge held.
The union chair defends a pay cut until someone reads his expense claim.
Miriam swears the compass is sound. A deckhand moves the iron stove.
Colin has denied firing the first shot. His brother brings in a witness.
A breeder boasts of an unbroken pedigree until the vet checks a microchip.
The designer who dismissed a safety complaint watches a buckle give way.
Phil refuses refunds on principle. His daughter arrives with a broken kettle.
An abbess blames hungry novices for missing apples until she sees hoofprints.
Hazel defended the demolition in public. A surveyor uncovers the original foundation.
A trader claims the scales are fair until a child weighs the same coin twice.
Russ says his sister never visited their mother. A nurse opens the visitors' book.
An astronomer stakes her job on a planet that vanishes when a lens is cleaned.
Janet has banned dogs from the shelter. A rescue team brings one in.
A councilor promised clean water. His nephew fills a jar from the school tap.
A music critic hears a blind performance by the pianist he calls a fraud.
Dale refuses to hire veterans until he reads his best employee's discharge papers.
A rancher who shot a wolf finds a loose pack of dogs among the sheep.
A coach sees footage of the foul he insisted his captain never committed.
Pat attributes the harvest to expensive seed. An untouched strip yields twice as much.
A magistrate recognizes his own seal on a warrant he declared forged.
A surgeon certain of a diagnosis receives the tissue report during rounds.
Curtis demands a promotion for seniority. A colleague brings out the original payroll.
The captain has denied ghosts exist. A dead sailor answers roll call.
Agnes disputes the flood warning until water curls under the vestry door.
A factory owner insists the night shift is idle until he sees the output ledger.
A chef who mocked canned food asks for the winning recipe.
Gordon cites a family tradition until his aunt plays a home movie.
An engineer who endorsed the dam sees a crack spreading across the spillway.
The principal blames a prank on seniors. A janitor identifies the culprit.
A driver refuses to wear glasses until the examiner reads the sign aloud.
Bernice spent years defending the family lawyer. A second will turns up.
An officer swears his patrol covered the orchard. Snow shows a single set of tracks.
A director fires an actor for forgetting lines and receives a revised script.
Ray insists nobody warned him about the tide. His voice comes over the radio replay.
The guild bans machine embroidery. Its president discovers how her prize sash was made.
A judge who condemned a poacher sees his own trap in the evidence room.
A mother dismisses her daughter's job until a bank officer explains the mortgage.
Gil claims he built the porch alone. A carpenter asks for overdue wages.
A monk preaches thrift while the bursar unpacks an invoice for imported honey.
A foreman swears the shafts connect until the survey crew breaks through to daylight.
Shirley blames a rival for a rumor until she sees the original message.
A colonial governor denies food shortages. The palace cook serves boiled weeds.
A landlord calls the damp imaginary until his hand goes through the wall.
Stanley says his horse won fairly until a steward produces the finish photo.
A programmer who dismissed a complaint sees duplicate charges on her own bill.
A village elder has forbidden travel north. A messenger arrives with medicine.
A tutor calls the boy lazy until he watches him try to read by lamplight.
Rhonda vouches for her partner's whereabouts until she hears a station announcement.
A curator defends a costly acquisition. The conservator finds synthetic glue.
The fleet commander promises a safe landing. A pilot sends a live surface image.
A grocer accuses a cashier of theft until a repairman opens the register casing.
Roger opposes a public footpath until he needs access to his stranded cattle.
A publisher boasts that every reader pays until his assistant counts complimentary copies.
A florist denies overbooking. Two brides arrive for the same bouquet.
The landlord insists his roof is new until a roofer dates the tiles.
A professor dismisses a student's translation until a second tablet is unearthed.
Diana has campaigned against overtime. A supplier moves the delivery date forward.
The expedition leader insists on the eastern route until the guide shows a fresh avalanche.
""",
    "on_the_record_vs_therapy_speak": """\
At Sunday lunch Pam asks her brother why he sold their mother's car.
A deputy asks the sheriff about a missing file in front of reporters.
Two former partners run a raffle together at their daughter's school.
During a fitting Ruth learns her sister has picked another bridesmaid.
A waiter asks his father for a raise while regulars linger over dessert.
At a retirement party the new manager thanks everyone except the founder.
Keith asks his ex to return a garage remote at a neighborhood meeting.
A ship's doctor questions a pilot's drinking within earshot of the crew.
A royal tutor asks the queen who will educate her younger son.
At a reunion Tina sits beside the friend who dropped her from the band.
A new recruit asks a sergeant about a nickname during inspection.
Two widowers discuss the cost of a shared memorial at choir practice.
A son requests the house keys while his parents show buyers around.
During a broadcast a singer asks her accompanist about a canceled tour.
A team captain visits the injured player he replaced on selection day.
At the stockyard Joan asks her uncle for a share of the sale.
Two astronauts record a birthday greeting for the colleague they left behind.
A priest asks his brother about unpaid rent in the parish queue.
A seamstress confronts her apprentice over a copied pattern at market.
During a family portrait the youngest daughter asks who invited Dad.
A town clerk reads a resignation letter aloud to its author at a hearing.
Chris asks his husband about separate tickets as their friends board the train.
A shop steward questions his wife's new office job on the factory floor.
Two cousins negotiate who gets to carry the coffin past the cameras.
A passenger recognizes the driver who testified against him on a crowded bus.
A senior nurse corrects her mother's account of an accident during visiting hours.
At the opening a painter meets the collector who returned her first sale.
Two sisters settle a debt while serving tea to their grandmother.
A sailor finds his fiancée dancing with his messmate at the dockside ball.
A wizard asks a former pupil for work during an awards banquet.
The choir director asks his daughter to audition again in front of her classmates.
A taxi driver asks a regular about a bad review while taking her to court.
At a christening Paul asks who chose the baby's middle name.
Two scientists share a podium after only one receives credit for a discovery.
A deputy head asks the principal about a transfer during playground duty.
A grandmother asks her son to pay for groceries at a busy checkout.
Two actors discuss their divorce while signing programs after a matinee.
A rookie asks a mechanic about his father's crash during a pit stop.
The cook asks the innkeeper about a locked pantry while guests eat.
At a rescue drill a volunteer meets the neighbor who refused to help last winter.
""",
    "umwelt_vs_human_costume": """\
Follow a mole encountering a buried drainpipe beneath a flooded lawn.
Follow an octopus investigating a jar wedged in a reef.
Follow a bat hunting above a floodlit tennis court.
Follow a honeybee returning to a hive moved across the garden.
Follow a greyhound tracking a lost glove through a cattle yard.
Follow a spider on a web strung across a vibrating loudspeaker.
Follow a salmon approaching a new fish ladder at dusk.
Follow a barn owl hunting in a barn full of running machinery.
Follow an elephant calf crossing a dry streambed behind the herd.
Follow a garden snail reaching a strip of copper after rain.
Follow a hermit crab testing a shell in a retreating tide.
Follow an ant finding the colony trail interrupted by a bicycle tire.
Follow a shark circling a leaking bait cage in cloudy water.
Follow a pigeon released above unfamiliar apartment towers.
Follow a fox approaching a campsite where soup has boiled over.
Follow a cuttlefish crossing pale sand toward a patch of weed.
Follow a frog beneath a jetty during the first spring boat race.
Follow a snake entering a greenhouse warmed by underground pipes.
Follow a mouse searching a flour sack in a rocking barge.
Follow a seal pursuing fish under a sheet of broken ice.
""",
}
