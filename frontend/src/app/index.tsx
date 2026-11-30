import { Image } from 'expo-image';
import { Link } from 'expo-router';
import { SymbolView } from 'expo-symbols';
import { Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import Animated, {
  Easing, FadeInDown, ReduceMotion, ZoomIn, useAnimatedStyle, useReducedMotion,
  useSharedValue, withTiming,
} from 'react-native-reanimated';
import { SafeAreaView } from 'react-native-safe-area-context';

const features = [
  { title: 'Replay your movement', detail: 'See a joint overlay on your original video.',
    icon: { ios: 'play.rectangle', android: 'play_circle', web: 'play_circle' } },
  { title: 'See what changed', detail: 'Review estimated rep counts and joint angles.',
    icon: { ios: 'chart.bar.xaxis', android: 'bar_chart', web: 'bar_chart' } },
  { title: 'Find a cue for your next set', detail: 'Jump to moments highlighted in your coaching feedback.',
    icon: { ios: 'text.bubble', android: 'chat_bubble', web: 'chat_bubble' } },
] as const;

const heroEntrance = FadeInDown.duration(420).withInitialValues({ translateY: 14 })
  .reduceMotion(ReduceMotion.System);
const photoEntrance = ZoomIn.duration(1050).easing(Easing.out(Easing.cubic))
  .withInitialValues({ scale: 1.09 }).reduceMotion(ReduceMotion.System);
const featureEntrances = features.map((_, index) => FadeInDown.delay(160 + index * 75)
  .duration(360).withInitialValues({ translateY: 10 }).reduceMotion(ReduceMotion.System));

export default function HomeScreen() {
  const reduceMotion = useReducedMotion();
  const buttonScale = useSharedValue(1);
  const buttonMotion = useAnimatedStyle(() => ({ transform: [{ scale: buttonScale.get() }] }));

  function animateButton(pressed: boolean) {
    if (!reduceMotion) {
      buttonScale.set(withTiming(pressed ? 0.97 : 1, { duration: pressed ? 95 : 160 }));
    }
  }

  return (
    <SafeAreaView edges={['top', 'left', 'right']} style={styles.screen}>
      <ScrollView contentContainerStyle={styles.scroll}>
        <View style={styles.content}>
          <View style={styles.wordmark}>
            <SymbolView name={{ ios: 'viewfinder', android: 'center_focus_strong', web: 'center_focus_strong' }}
              tintColor="#ddf78a" size={23} />
            <Text style={styles.brand}>FormReplay</Text>
          </View>

          <Animated.View style={styles.hero} entering={heroEntrance}>
            <View style={styles.photoFrame}>
              <Animated.View style={StyleSheet.absoluteFill} entering={photoEntrance}>
                <Image source={require('../../assets/images/formreplay-squat.jpg')} style={StyleSheet.absoluteFill}
                  contentFit="cover" contentPosition="center" accessibilityLabel="Lifter performing a barbell squat" />
              </Animated.View>
            </View>
            <View style={styles.heroCopy}>
              <Text accessibilityRole="header" style={styles.title}>See how you lift.</Text>
              <Text style={styles.body}>Upload a set and see what your movement looks like rep by rep.</Text>
              <Animated.View style={buttonMotion}>
                <Link href="/analyze" asChild>
                  <Pressable accessibilityRole="button" onPressIn={() => animateButton(true)}
                    onPressOut={() => animateButton(false)}
                    style={({ pressed }) => [styles.cta, pressed && styles.pressed]}>
                    <Text style={styles.ctaText}>Analyze a lift</Text>
                    <SymbolView name={{ ios: 'arrow.right', android: 'arrow_forward', web: 'arrow_forward' }}
                      tintColor="#151a12" size={20} />
                  </Pressable>
                </Link>
              </Animated.View>
            </View>
          </Animated.View>

          <View style={styles.overview}>
            <Text accessibilityRole="header" style={styles.sectionTitle}>What you get</Text>
            {features.map((feature, index) => (
              <Animated.View key={feature.title} style={styles.feature} entering={featureEntrances[index]}>
                <View style={styles.icon}>
                  <SymbolView name={feature.icon} tintColor="#ddf78a" size={21} />
                </View>
                <View style={styles.featureCopy}>
                  <Text style={styles.featureTitle}>{feature.title}</Text>
                  <Text style={styles.body}>{feature.detail}</Text>
                </View>
              </Animated.View>
            ))}
          </View>
        </View>
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  screen: { flex: 1, backgroundColor: '#121614' },
  scroll: { paddingHorizontal: 20, paddingTop: 14, paddingBottom: 22 },
  content: { width: '100%', maxWidth: 620, alignSelf: 'center', gap: 21 },
  wordmark: { flexDirection: 'row', alignItems: 'center', gap: 9 },
  brand: { color: '#f4f6ef', fontSize: 24, letterSpacing: -0.9, fontWeight: '800' },
  hero: { backgroundColor: '#1c221e', borderRadius: 21, overflow: 'hidden' },
  photoFrame: { width: '100%', aspectRatio: 1.65, backgroundColor: '#252d26', overflow: 'hidden' },
  heroCopy: { paddingHorizontal: 18, paddingVertical: 16, gap: 8 },
  title: { color: '#f4f6ef', fontWeight: '800', fontSize: 34, letterSpacing: -1.4 },
  body: { color: '#b8c2b9', fontSize: 14, lineHeight: 20 },
  cta: { marginTop: 6, backgroundColor: '#ddf78a', minHeight: 49, borderRadius: 12,
    alignItems: 'center', justifyContent: 'space-between', paddingHorizontal: 15, flexDirection: 'row' },
  pressed: { opacity: 0.78 },
  ctaText: { color: '#151a12', fontWeight: '800', fontSize: 15 },
  overview: { gap: 9 },
  sectionTitle: { color: '#f4f6ef', fontSize: 20, fontWeight: '800', marginBottom: 2 },
  feature: { flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 56 },
  icon: { backgroundColor: '#242d25', width: 43, height: 43, borderRadius: 12,
    justifyContent: 'center', alignItems: 'center' },
  featureCopy: { flex: 1, gap: 2 },
  featureTitle: { color: '#f4f6ef', fontSize: 15, fontWeight: '700' },
});
