# Identity corroboration

The extraction retains the original DINOv2 association, same-frame contrast
test and bounded feature memory. Its pinned behavior is available only
through the local evaluator for controlled comparisons. The ordinary CLI
uses the conservative policy.

At initialization the validated target is the only positive anchor. The
perception pipeline collects immutable shape, color and normalized texture
signatures from its visible RGB mask and, where available, from other
disjoint instances in that snapshot. Later there is still only one local
track. An independent gate compares the eligible regions with those
signatures, refuses uncertain matches or known distractors, and can only
veto the DINO association. It cannot promote a new identity or silently
replace the selected object. Rejected observations do not update feature
memory, emit a tracking box, or emit a 3D point.

The visual check uses robust Lab color quantiles, normalized silhouettes
and luminance pattern corroboration where the initial object has usable
texture. The crop tests can compare quarter-turn orientations and do not
use the object's screen position as an identity cue. Very different
viewpoints, lighting/texture, merging or tiny masks can still produce
legitimate abstentions. After loss, two consecutive corroborated candidates
must also have consistent appearance and local motion before a new
coordinate is published. This is temporal corroboration, not independent
probabilities or proof of physical identity.

Later unknown objects are not added as trusted negatives from a guessed
identity. In particular, if an unseen lookalike looks the same in RGB-D,
the system can output an erroneous recovery. The supplied holdouts include
this case rather than hiding it. Use the measured scenario and output
state, not a claimed generic reliability rate.
