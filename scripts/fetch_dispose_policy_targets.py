"""Public instruction vocabulary used by the first fixed FD600 baseline."""

TARGET_NAMES = {
    'cola_bottle': 'cola bottle', 'can_of_soda': 'soda can',
    'water_bottle': 'water bottle', 'coffee_cup': 'coffee cup', 'paper_cup': 'paper cup',
    'apple':'apple','banana':'banana','box_of_crackers':'cracker box','sponge':'sponge',
    'hairbrush':'hairbrush','baby_shoe':'baby shoe','stapler':'stapler','mouse':'computer mouse',
    'tennis_ball':'tennis ball','toothbrush':'toothbrush','alarm_clock':'alarm clock','paper_bag':'paper bag',
}
DEFINITIONS = {
    'cola_bottle': 'A narrow-neck beverage bottle with a cola-style red-and-white label. It may be transparent glass or plastic, empty or filled; dark liquid is not required.',
    'can_of_soda': 'A metal beverage can with a pull-tab top, without a bottle neck. Exclude bottles and open drinking cups.',
    'water_bottle': 'A drinking-water bottle, usually clear plastic with a narrow neck and cap. Exclude cola-branded bottles, metal cans and cups.',
    'coffee_cup': 'A reusable ceramic or glass drinking cup or mug, typically with a handle and an open wide mouth. Exclude disposable paper cups and narrow-neck bottles.',
    'paper_cup': 'A disposable paper drinking cup with a wide mouth and tapered body, usually without a handle. Exclude reusable ceramic mugs, bottles and metal cans.',
    'trash_can': 'An open-top wastebasket or trash container standing on the floor. Exclude cups, plant pots, stools and sinks.',
    'ordinary_bottle': 'Another type of bottle, such as a juice bottle, which is neither a cola bottle nor a drinking-water bottle.',
    'apple':'A whole apple fruit with a rounded body, stem indentation and red, green or yellow skin.',
    'banana':'A curved elongated banana fruit, usually yellow, with tapered ends. Exclude straight tools.',
    'box_of_crackers':'A rectangular cardboard cracker package with printed food branding. Exclude loose crackers and furniture.',
    'sponge':'A small rectangular cleaning sponge with a porous or scouring surface. Exclude large cushions and paper sheets.',
    'hairbrush':'A handheld hairbrush with a handle and a head covered with bristles. Exclude toothbrushes and loose hair.',
    'baby_shoe':'A small infant shoe with a sole and an opening for the foot. Exclude adult footwear and cups.',
    'stapler':'A small desktop stapler with a wedge-like upper lever and a flat lower base. Exclude scissors and books.',
    'mouse':'A computer pointing-device mouse with a rounded low body and buttons. Not an animal.',
    'tennis_ball':'A small fuzzy tennis ball, typically yellow or green with a curved seam. Exclude round fruit and large sports balls.',
    'toothbrush':'A narrow handheld toothbrush with a long slender handle and a small bristled head. Exclude large hairbrushes.',
    'alarm_clock':'A small freestanding bedside alarm clock with a visible clock face or time display. Exclude wall clocks and wristwatches.',
    'paper_bag':'A freestanding paper shopping bag, possibly with handles, made of folded paper panels. Exclude cardboard boxes and fabric handbags.',
}
ALIASES = {'cola bottle':'cola_bottle','coca-cola bottle':'cola_bottle','coke bottle':'cola_bottle',
           'soda can':'can_of_soda','water bottle':'water_bottle',
           'coffee cup':'coffee_cup','mug':'coffee_cup','paper cup':'paper_cup',
           'trash can':'trash_can','garbage bin':'trash_can','wastebasket':'trash_can'}
ALIASES.update({'cracker box':'box_of_crackers','box of crackers':'box_of_crackers',
                'hair brush':'hairbrush','baby shoe':'baby_shoe','infant shoe':'baby_shoe','computer mouse':'mouse'})
ALIASES.update({'tennis ball':'tennis_ball','alarm clock':'alarm_clock','paper bag':'paper_bag'})

def category_from_instruction(instruction):
    text=instruction.lower()
    matches=[category for category,label in TARGET_NAMES.items() if label in text]
    if len(matches)!=1:raise ValueError(f'Expected one supported target in instruction: {instruction!r}')
    return matches[0]

def detection_prompt(category):
    return (f'Locate the three-dimensional {category} in this robot camera image. {DEFINITIONS[category]} '
            'Box the object itself, not an entire table or other background. '
            f'Return ONLY a JSON list: [{{"label":"{category}","bbox":[x1,y1,x2,y2]}}], '
            'coordinates normalized to 0..1000. If absent return [].')
